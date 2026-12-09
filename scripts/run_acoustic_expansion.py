#!/usr/bin/env python3
"""Extract and analyze recording-aligned, expanded acoustics on development data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mpower_common import save_json, version_info, write_table
from src.data.acoustic_probe import load_wave, local_smile, manifest, sha256
from src.data.benchmark import digest
from src.data.expanded_acoustics import expanded_measurements


def source_egemaps(root, frame, fingerprint):
    tables, signatures = [], set()
    for folder in sorted(root.glob('[0-9][0-9][0-9]')):
        receipt = json.loads((folder / 'DONE.json').read_text())
        if receipt['manifest_sha256'] != fingerprint:
            raise ValueError('Prior acoustic cache belongs to another development manifest')
        signatures.add(receipt['signature'])
        table = pd.read_parquet(folder / 'features.parquet')
        subset = table.loc[table.context.eq('full')]
        if len(subset) != receipt['count']:
            raise ValueError('Prior acoustic shard has a mismatched recording count')
        tables.append(subset[['recording_id', *[k for k in table if k.startswith('egemaps__')]]])
    if len(signatures) != 1:
        raise ValueError('Expected all prior shards from one acoustic extraction')
    table = pd.concat(tables).set_index('recording_id', verify_integrity=True)
    if len(table.columns) != 88 or not frame.recording_id.isin(table.index).all():
        raise ValueError('Prior full-span eGeMAPS cache does not cover the selected cohort')
    return table.loc[frame.recording_id].reset_index(), signatures.pop()


def one(row, settings, config_root):
    import opensmile
    from extract_acoustic_features import extract

    y = load_wave(row)
    primary, statuses, pitch = extract(y, 16000, settings, include_egemaps=False)
    extra = expanded_measurements(y, 16000, pitch, settings['qc'])
    extractor = local_smile(config_root, opensmile.FeatureSet.ComParE_2016)
    try:
        compare = extractor.process_signal(y, 16000).iloc[0].to_numpy(dtype=np.float32)
        status = 'ok'
    except (RuntimeError, ValueError):
        compare = np.full(len(extractor.feature_names), np.nan, dtype=np.float32)
        status = 'compare_error'
    return ({'recording_id': row.recording_id, **primary, **extra,
             'spectral_status': statuses['spectral'], 'compare_status': status}, compare)


def extract_shard(base, cfg, frame, fingerprint, out, shard, workers):
    import opensmile

    settings_path = REPO / 'configs/mpower_preprocessing.yaml'
    settings = yaml.safe_load(settings_path.read_text())
    parts = np.array_split(np.arange(len(frame)), cfg['shards'])
    if not 0 <= shard < len(parts) or not len(parts[shard]):
        raise ValueError('Unknown or empty feature shard')
    frame = frame.iloc[parts[shard]].reset_index(drop=True)
    old, upstream = source_egemaps(base / cfg['prior_acoustic_run'] / 'features', frame, fingerprint)
    files = [REPO / 'src/data/expanded_acoustics.py', settings_path,
             REPO / 'scripts/extract_acoustic_features.py']
    from inspect import getsource
    signature = digest({'versions': version_info(), 'files': {p.name: sha256(p) for p in files},
                        'extractor': getsource(one) + getsource(source_egemaps),
                        'previous_egemaps': upstream, 'manifest': fingerprint, 'shards': cfg['shards']})
    root = out / 'expanded' / f'{shard:03d}'
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / 'DONE.json'
    expected = {'extraction_signature': signature, 'manifest_sha256': fingerprint,
                'recordings': len(frame), 'shard': shard, 'test_labels_read': False}
    targets = root / 'targets.parquet'
    compare_path = root / 'compare.parquet'
    if (receipt.exists() and json.loads(receipt.read_text()) == expected
            and targets.is_file() and compare_path.is_file()):
        print(f'Shard {shard} already complete', flush=True)
        return
    receipt.unlink(missing_ok=True)
    rows, compare = [], []
    with TemporaryDirectory(prefix='mpower-expansion-smile-') as scratch:
        config_root = str(Path(scratch) / 'config')
        shutil.copytree(Path(opensmile.__file__).parent / 'core/config', config_root)
        extractor = local_smile(config_root, opensmile.FeatureSet.ComParE_2016)
        names = ['compare__' + name for name in extractor.feature_names]
        task = partial(one, settings=settings, config_root=config_root)
        inputs = [SimpleNamespace(**r) for r in frame[['recording_id', 'waveform_path',
                                                       'primary_sample_count']].to_dict('records')]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (values, compare_row) in enumerate(pool.map(task, inputs, chunksize=8), start=1):
                rows.append(values)
                compare.append(compare_row)
                if i == 1 or i % 250 == 0:
                    print(f'Shard {shard}: {i}/{len(inputs)}', flush=True)
    other = pd.DataFrame(rows)
    if not other.recording_id.equals(old.recording_id):
        raise ValueError('Misaligned acoustic cache')
    write_table(other.join(old.drop(columns='recording_id')), targets)
    write_table(pd.DataFrame(np.stack(compare), columns=names).assign(recording_id=other.recording_id),
                compare_path)
    save_json(receipt, expected)
    print(f'Shard {shard} complete: {len(frame)} recordings', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['extract', 'repeatability', 'audit', 'embed', 'layers', 'analyze', 'layer_analysis', 'cached_layer_analysis', 'tuned_probes', 'compare'])
    p.add_argument('--config', type=Path, default=REPO / 'configs/acoustic_expansion.yaml')
    p.add_argument('--shard', type=int, default=int(os.getenv('SLURM_ARRAY_TASK_ID', '0')))
    p.add_argument('--workers', type=int, default=int(os.getenv('SLURM_CPUS_PER_TASK', '1')))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--initial-only', action='store_true', help='Extract the original first visit of every participant')
    p.add_argument('--model')
    args = p.parse_args()
    os.umask(0o077)
    cfg = yaml.safe_load(args.config.read_text())
    base = Path(os.environ['MPOWER_BENCHMARK_ROOT']).resolve()
    out = Path(os.environ['MPOWER_EXPANSION_ROOT']).resolve()
    if base not in out.parents or REPO == out or REPO in out.parents:
        raise ValueError('Use a dedicated output path under the approved benchmark root')
    sources = [base / cfg[key] for key in ('protocol_run', 'prior_acoustic_run', 'hear_run')]
    if any(out == source or source in out.parents or out in source.parents for source in sources):
        raise ValueError('Use an output path separate from previous runs')
    if args.stage in {'embed', 'layers', 'analyze', 'layer_analysis', 'cached_layer_analysis', 'tuned_probes'}:
        args.model = args.model or cfg['models'][args.shard]
        if args.model not in cfg['models']:
            raise ValueError('Unknown encoder')
    frame, fingerprint = manifest(sources[0] / 'snapshot')
    if args.initial_only:
        out = out / 'initial_visits'
        frame = frame.loc[frame.initial_recording].reset_index(drop=True)
    if args.smoke:
        out = out / 'smoke'
        cfg.update(shards=1, bootstrap_replicates=30)
        first = frame[frame.initial_recording].groupby(['split', 'label']).sample(n=16, random_state=cfg['seed'])
        frame = frame.loc[first.index].sort_index().reset_index(drop=True)
    if args.stage == 'extract':
        extract_shard(base, cfg, frame, fingerprint, out, args.shard, args.workers)
    elif args.stage == 'repeatability':
        from src.data.expansion_reliability import split_half
        split_half(frame, fingerprint, out, cfg, args.workers)
    elif args.stage == 'audit':
        from src.data.expansion_audit import audit
        audit(cfg, frame, fingerprint, out)
    elif args.stage in {'embed', 'layers'}:
        from src.models.expansion_embeddings import embed, collect_layers
        method = embed if args.stage == 'embed' else collect_layers
        method(base, cfg, frame, fingerprint, out, args.model)
    elif args.stage in {'layer_analysis', 'cached_layer_analysis'}:
        from src.training.expansion_analysis import analyze_layers
        analyze_layers(cfg, frame, fingerprint, out, args.model,
                       previous_cache=args.stage == 'cached_layer_analysis')
    elif args.stage == 'tuned_probes':
        from src.training.expansion_analysis import tune_primary_probes
        tune_primary_probes(cfg, frame, fingerprint, out, args.model)
    elif args.stage == 'compare':
        from src.training.expansion_analysis import compare
        compare(cfg, frame, fingerprint, out)
    else:
        from src.training.expansion_analysis import analyze
        analyze(base, cfg, frame, fingerprint, out, args.model)


if __name__ == '__main__':
    main()
