"""Within-recording split-half stability on a fixed training-only sample."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from mpower_common import save_json, write_table
from src.data.acoustic_probe import load_wave, local_smile
from src.data.expanded_acoustics import expanded_measurements
from src.data.expansion_audit import feature_family
from src.training.expansion_probes import reconstruction_scores

REPO = Path(__file__).resolve().parents[2]


def halves(row, settings, config_root):
    import opensmile
    from extract_acoustic_features import extract

    y = load_wave(row)
    values = []
    for signal in np.array_split(y, 2):
        features, _, pitch = extract(signal, 16000, settings, include_egemaps=False)
        extra = expanded_measurements(signal, 16000, pitch, settings['qc'])
        for feature_set, prefix in [(opensmile.FeatureSet.eGeMAPSv02, 'egemaps'),
                                    (opensmile.FeatureSet.ComParE_2016, 'compare')]:
            sm = local_smile(config_root, feature_set)
            output = sm.process_signal(signal, 16000).iloc[0].to_dict()
            features.update({prefix + '__' + name: value for name, value in output.items()})
        values.append({k: v for k, v in {**features, **extra}.items() if '__' in k})
    return values


def split_half(frame, fingerprint, out, cfg, workers):
    import opensmile

    root = out / 'repeatability'
    root.mkdir(parents=True, exist_ok=True)
    (root / 'DONE.json').unlink(missing_ok=True)
    available = frame.loc[frame.initial_recording & frame.split.eq('train') & frame.primary_sample_count.ge(64000)]
    n = min(64, available.groupby('label').size().min())
    if n < 3:
        raise ValueError('Insufficient training recordings with two usable halves')
    chosen = available.groupby('label').sample(n=int(n), random_state=cfg['seed'])
    inputs = [SimpleNamespace(**r) for r in chosen[['waveform_path', 'primary_sample_count']].to_dict('records')]
    settings = yaml.safe_load((REPO / 'configs/mpower_preprocessing.yaml').read_text())
    with TemporaryDirectory(prefix='mpower-halves-smile-') as scratch:
        local = Path(scratch) / 'config'
        shutil.copytree(Path(opensmile.__file__).parent / 'core/config', local)
        task = partial(halves, settings=settings, config_root=str(local))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(task, inputs, chunksize=4))
    left = pd.DataFrame([a for a, _ in pairs]).replace([np.inf, -np.inf], np.nan)
    right = pd.DataFrame([b for _, b in pairs]).reindex(columns=left.columns).replace([np.inf, -np.inf], np.nan)
    a, b = left.to_numpy(), right.to_numpy()
    score = reconstruction_scores(a, b).drop(columns='r2')
    iqr = pd.concat([left, right], ignore_index=True).quantile(.75) - pd.concat(
        [left, right], ignore_index=True).quantile(.25)
    score['mae_relative_to_iqr'] = np.divide(score.mae, iqr.to_numpy(),
                                            out=np.full(len(iqr), np.nan), where=iqr.to_numpy() > 0)
    score['feature'] = left.columns
    score['family'] = [feature_family(c) for c in left.columns]
    write_table(score, root / 'split_half.csv')
    save_json(root / 'DONE.json', {'manifest_sha256': fingerprint, 'training_people': len(chosen),
              'definition': 'Spearman and absolute differences for halves of a single sustained recording',
              'test_labels_read': False})
    print(f'Split-half acoustic stability: {len(chosen)} training people and {left.shape[1]} descriptors', flush=True)
