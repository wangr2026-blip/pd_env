"""Cache readouts and pool layer outputs on canonical development visits."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mpower_common import save_json
from scripts.run_acoustic_interpretability import store_vectors
from src.data.acoustic_probe import load_wave, sha256
from src.data.benchmark import digest
from src.data.frozen_protocol import common_windows

REPO = Path(__file__).resolve().parents[2]


def audit_source(out, fingerprint):
    receipt = json.loads((out / 'audit/DONE.json').read_text())
    if receipt['manifest_sha256'] != fingerprint or receipt['test_labels_read']:
        raise ValueError('Acoustic audit belongs to a different development snapshot')
    return receipt['extraction_signature']


def pooled_cache(protocol, hear, first, fingerprint, model, context):
    if model == 'hear':
        root = hear / 'runs/frozen'
        proof = json.loads((root / 'DONE.json').read_text())
        cache = root / proof['signature']
    else:
        root = protocol / 'runs' / model / context
        proof = json.loads((root / 'provenance.json').read_text())
        complete = json.loads((root / 'DONE.json').read_text())
        if (not complete['encoder_unchanged'] or complete['test_labels_read']
                or proof['context'] != context or complete['manifest_sha256'] != fingerprint):
            raise ValueError('Frozen run did not pass its provenance checks')
        cache = protocol / 'pooled_features' / model / context / proof['signature']
    if proof['manifest_sha256'] != fingerprint or proof['test_labels_read']:
        raise ValueError('Incompatible embedding cache')
    records = {}
    for i, r in enumerate(first.itertuples(index=False)):
        key = digest({'recording_id': r.recording_id, 'source': r.file_sha256,
                      'derived': r.mono16k_sha256, 'signature': proof['signature']})
        with np.load(cache / (key + '.npz'), allow_pickle=False) as f:
            if i == 0:
                records = {k: np.empty((len(first), f[k].size), dtype=np.float32) for k in f}
            if set(records) != set(f.files):
                raise ValueError('Inconsistent cached representation inventory')
            for name in records:
                records[name][i] = f[name]
    if not all(np.isfinite(v).all() for v in records.values()):
        raise ValueError('Nonfinite vectors')
    return records, proof['signature']


def embed(base, cfg, frame, fingerprint, out, model):
    acoustic_signature = audit_source(out, fingerprint)
    root = out / 'embeddings' / model
    root.mkdir(parents=True, exist_ok=True)
    first = frame.loc[frame.initial_recording]
    for context in (['matched_2s'] if model == 'hear' else ['full', 'matched_2s']):
        records, upstream = pooled_cache(base / cfg['protocol_run'], base / cfg['hear_run'],
                                         first, fingerprint, model, context)
        signature = digest({'cache': upstream, 'manifest': fingerprint, 'acoustics': acoustic_signature})
        store_vectors(root / f'{context}.npz', first.recording_id, records, signature)
        save_json(root / f'{context}.json', {'signature': signature, 'manifest_sha256': fingerprint,
                  'acoustic_signature': acoustic_signature, 'test_labels_read': False,
                  'participants': len(first), 'context': context})
        print(f'{model} {context}: {len(records)} cached representations for {len(first)} participants', flush=True)


def collect_layers(base, cfg, frame, fingerprint, out, model):
    import torch
    from src.models.frozen import ProtocolEncoder
    from src.models.hear import HearAdapter, frontend

    acoustic_signature = audit_source(out, fingerprint)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('Layer extraction requires a GPU')
    first = frame.loc[frame.initial_recording]
    model_root = Path(os.environ['MPOWER_MODEL_ROOT'])
    if model == 'hear':
        encoder = HearAdapter.from_local(model_root, REPO / 'configs/pretrained_models.lock.json').to('cuda').eval()
        provenance = encoder.asset
        context = 'matched_2s'
        depth = encoder.backbone.config.num_hidden_layers

        def vectors(y):
            windows, _ = common_windows(y, context)
            result = encoder.backbone(frontend(windows).to('cuda'), output_hidden_states=True)
            return {f'block_{i}': z.float().mean(dim=(0, 1)).cpu().numpy()
                    for i, z in enumerate(result.hidden_states[1:], start=1)}
    else:
        native = yaml.safe_load((REPO / 'configs/frozen_model_testing.yaml').read_text())
        encoder = ProtocolEncoder(model, native, model_root)
        provenance = encoder.provenance
        context = 'full'
        depth = getattr(encoder.model.config, 'num_hidden_layers', None) or encoder.model.config.encoder_layers
        taps = [f'block_{i}' for i in range(1, depth + 1)]
        if depth // 2:
            # The existing cache already contains the middle hidden block for speech models.
            if encoder.kind != 'audio-spectrogram-transformer':
                taps.remove(f'block_{depth // 2}')

        def vectors(y):
            data = encoder.represent(y, taps)
            return {name: data[name + '/mean'] for name in taps}
    root = out / 'layers' / model
    root.mkdir(parents=True, exist_ok=True)
    signature = digest({'encoder': provenance, 'manifest': fingerprint, 'context': context,
                        'acoustics': acoustic_signature, 'torch': torch.__version__,
                        'code': sha256(Path(__file__)), 'pooling': 'mean'})
    extracted = {}
    if model != 'hear' and encoder.kind != 'audio-spectrogram-transformer':
        cached, _ = pooled_cache(base / cfg['protocol_run'], base / cfg['hear_run'], first,
                                  fingerprint, model, context)
        middle = f'block_{depth // 2}'
        extracted[middle] = cached[middle + '/mean/window_mean']
        del cached
    with torch.inference_mode():
        for j, row in enumerate(first.itertuples()):
            result = vectors(load_wave(row))
            for name, vector in result.items():
                if not np.isfinite(vector).all():
                    raise ValueError('Invalid layer embedding')
                if j == 0:
                    extracted[name] = np.empty((len(first), len(vector)), dtype=np.float32)
                extracted[name][j] = vector
            if j == 0 or (j + 1) % 256 == 0:
                print(f'{model}: {j + 1}/{len(first)} initial recordings', flush=True)
    if len(extracted) != depth:
        raise ValueError('Missing layer readouts')
    store_vectors(root / f'{context}.npz', first.recording_id, extracted, signature)
    save_json(root / f'{context}.json', {'signature': signature, 'manifest_sha256': fingerprint,
              'acoustic_signature': acoustic_signature, 'test_labels_read': False,
              'participants': len(first), 'blocks': depth, 'context': context})
