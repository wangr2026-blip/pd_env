#!/usr/bin/env python3
"""Extract paired targets, re-embed selected HeAR checkpoints, or analyze development data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mpower_common import save_json, version_info, write_table
from src.data.acoustic_probe import cache_sources, extract_recording, load_vectors, load_wave, manifest, sha256
from src.data.benchmark import digest
from src.data.frozen_protocol import common_windows


def store_vectors(path, ids, vectors, signature):
    temporary = path.with_suffix('.tmp.npz')
    np.savez(temporary, recording_ids=np.asarray(ids, dtype=str), signature=signature, **vectors)
    temporary.replace(path)


def feature_row(row, pitch, sources, config_root):
    return extract_recording(row, pitch, config_root), load_vectors(row, sources)


def feature_signature(cfg, fingerprint, sources):
    files = [Path(__file__), REPO / 'src/data/acoustic_probe.py',
             REPO / 'scripts/extract_acoustic_features.py', REPO / 'src/data/frozen_protocol.py',
             REPO / 'configs/mpower_preprocessing.yaml']
    return digest({'manifest': fingerprint, 'inputs': {k: list(v[1:]) for k, v in sources.items()},
                   'code': {p.name: sha256(p) for p in files}, 'versions': version_info(),
                   'shards': cfg['feature_shards']})


def features(frame, cfg, out, protocol, hear, fingerprint, shard, workers):
    pitch = yaml.safe_load((REPO / 'configs/mpower_preprocessing.yaml').read_text())['pitch']
    sources = cache_sources(cfg, protocol, hear, fingerprint)
    signature = feature_signature(cfg, fingerprint, sources)
    parts = np.array_split(np.arange(len(frame)), cfg['feature_shards'])
    if not 0 <= shard < len(parts) or not len(parts[shard]):
        raise ValueError('Invalid or empty feature shard')
    out = out / 'features' / f'{shard:03d}'
    out.mkdir(parents=True, exist_ok=True)
    frame = frame.iloc[parts[shard]]
    receipt = out / 'DONE.json'
    expected = {'signature': signature, 'manifest_sha256': fingerprint, 'count': len(frame), 'shard': shard}
    if receipt.exists() and json.loads(receipt.read_text()) == expected:
        print(f'Shard {shard}: verified completion marker for {len(frame)} recordings', flush=True)
        return
    receipt.unlink(missing_ok=True)
    rows = []
    inputs = [SimpleNamespace(**row) for row in frame.to_dict(orient='records')]
    vectors = {name: [] for name in sources}
    import opensmile

    print(f'Shard {shard}: starting {len(frame)} recordings on {workers} workers', flush=True)
    with tempfile.TemporaryDirectory(prefix='mpower-egemaps-') as scratch:
        local_config = Path(scratch) / 'config'
        shutil.copytree(Path(opensmile.__file__).parent / 'core/config', local_config)
        task = functools.partial(feature_row, pitch=pitch, sources=sources, config_root=str(local_config))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (acoustics, embeddings) in enumerate(pool.map(task, inputs, chunksize=8), 1):
                rows.extend(acoustics)
                for name, value in embeddings.items():
                    vectors[name].append(value)
                if i == 1 or i % 250 == 0:
                    print(f'Shard {shard}: {i}/{len(frame)} recordings', flush=True)
    write_table(pd.DataFrame(rows), out / 'features.parquet')
    store_vectors(out / 'vectors.npz', frame.recording_id, {k: np.stack(v) for k, v in vectors.items()}, signature)
    save_json(receipt, expected)
    print(f'Shard {shard}: completed {len(frame)} recordings', flush=True)


def embedded_hear(frame, cfg, out, hear, adaptation, fingerprint, method, smoke):
    import joblib
    import torch
    from src.models.hear import frontend
    from src.models.literature_adapter import LiteratureAdapter

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('HeAR checkpoint extraction needs an allocated GPU')
    source = adaptation / 'runs' / method
    done = json.loads((source / 'DONE.json').read_text())
    if done['status'] != 'complete' or done['test_labels_read'] or done['method'] != method:
        raise ValueError('Invalid HeAR adaptation receipt')
    checkpoint = source / 'best.pt'
    checkpoint_sha = sha256(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    options = state['config']
    recorded = json.loads((source / 'provenance.json').read_text())['config']
    lp_path = hear / 'runs/frozen/heads/mean/logistic/head.joblib'
    if (options != recorded or options['manifest_sha256'] != fingerprint
            or options['lp_head_sha256'] != sha256(lp_path) or state['epoch'] != done['selected_epoch']):
        raise ValueError('Selected checkpoint or LP source does not match recorded provenance')
    model = LiteratureAdapter(os.environ['MPOWER_MODEL_ROOT'], REPO, options, joblib.load(lp_path))
    model.load_state_dict(state['model'], strict=True)
    del state
    params = sum(p.numel() for p in model.backbone.parameters())
    trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    if trainable != done['trainable_backbone_parameters']:
        raise ValueError('Trainable parameter inventory differs from adaptation run')
    model.eval().to('cuda')
    initial = frame.loc[frame.initial_recording]
    expected = pd.read_csv(source / 'validation_predictions.csv', dtype={'recording_id': str})
    expected = expected.set_index('recording_id', verify_integrity=True)
    vectors = []
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(initial), 8):
            batch = initial.iloc[start:start + 8]
            windows = [common_windows(load_wave(row), 'matched_2s')[0] for row in batch.itertuples()]
            front = frontend([window for recording in windows for window in recording]).to('cuda')
            pooled = model.backbone(front).pooler_output
            z = torch.stack([v.mean(dim=0) for v in pooled.split([len(item) for item in windows])])
            if z.shape != (len(batch), 512) or not torch.isfinite(z).all():
                raise ValueError('Invalid adapted HeAR vector')
            vectors.extend(z.cpu().numpy())
            predictions.extend(torch.sigmoid(model.classify(z)).cpu().numpy())
            if start % 256 == 0:
                print(f'{method}: {start + len(batch)}/{len(initial)}', flush=True)
    validation = initial.split.eq('val').to_numpy()
    np.testing.assert_allclose(np.asarray(predictions)[validation].reshape(-1),
                               expected.loc[initial.loc[validation, 'recording_id'], 'probability'],
                               rtol=5e-4, atol=1e-4)
    target = out / 'hear' / method
    target.mkdir(parents=True, exist_ok=True)
    signature = digest({'checkpoint': checkpoint_sha, 'manifest': fingerprint, 'torch': torch.__version__,
                        'extractor_sha256': sha256(Path(__file__)), 'scope': 'canonical initial visits'})
    store_vectors(target / 'vectors.npz', initial.recording_id, {'embedding': np.stack(vectors)}, signature)
    save_json(target / 'DONE.json', {'method': method, 'signature': signature, 'manifest_sha256': fingerprint,
              'checkpoint_sha256': checkpoint_sha, 'epoch': done['selected_epoch'],
              'encoder_parameters': params, 'trainable_encoder_parameters': trainable,
              'participants': len(initial), 'validation_prediction_check': True,
              'smoke': smoke, 'test_labels_read': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['features', 'analyze', 'hear', 'compare_hear'])
    parser.add_argument('--config', type=Path, default=REPO / 'configs/acoustic_interpretability.yaml')
    parser.add_argument('--shard', type=int, default=int(os.getenv('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--workers', type=int, default=int(os.getenv('SLURM_CPUS_PER_TASK', '1')))
    parser.add_argument('--method', choices=['hear_lp_full', 'hear_lp_lora'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    cfg = yaml.safe_load(args.config.read_text())
    base = Path(os.environ['MPOWER_BENCHMARK_ROOT']).resolve()
    out = Path(os.environ['MPOWER_INTERPRETABILITY_ROOT']).resolve()
    if out == base or base not in out.parents or REPO in out.parents:
        raise ValueError('Use a dedicated output directory under the private benchmark root')
    protocol, hear, adaptation = [base / cfg[key] for key in ('protocol_run', 'hear_run', 'adaptation_run')]
    if any(out == source or source in out.parents or out in source.parents
           for source in [protocol, hear, adaptation]):
        raise ValueError('Analysis output must be separate from the input snapshots')
    frame, fingerprint = manifest(protocol / 'snapshot')
    if args.smoke:
        out = out / 'smoke'
        small = frame[frame.initial_recording].groupby(['split', 'label']).sample(n=20, random_state=cfg['seed'])
        frame = frame.loc[frame.participant_id.isin(small.participant_id)].sort_index().reset_index(drop=True)
        cfg.update(feature_shards=1, bootstrap_replicates=50)
    if args.stage == 'features':
        features(frame, cfg, out, protocol, hear, fingerprint, args.shard, args.workers)
    elif args.stage == 'hear':
        if args.method is None:
            parser.error('hear requires --method')
        embedded_hear(frame, cfg, out, hear, adaptation, fingerprint, args.method, args.smoke)
    else:
        from src.training.acoustic_interpretability import analyze, compare_hear
        run = analyze if args.stage == 'analyze' else compare_hear
        run(frame, cfg, out, fingerprint, args.smoke)


if __name__ == '__main__':
    main()
