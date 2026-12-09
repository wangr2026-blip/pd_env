"""Audit exact-span acoustics and their training-only coverage and redundancy."""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from mpower_common import save_json, write_table


def read_expanded(cfg, frame, fingerprint, out, initial_only=False):
    targets, compare, signatures = [], [], set()
    for shard, ix in enumerate(np.array_split(np.arange(len(frame)), cfg['shards'])):
        path = out / 'expanded' / f'{shard:03d}'
        receipt = json.loads((path / 'DONE.json').read_text())
        if (receipt['manifest_sha256'] != fingerprint or receipt['recordings'] != len(ix)
                or receipt['shard'] != shard or receipt['test_labels_read']):
            raise ValueError(f'Unexpected acoustic shard {shard}')
        signatures.add(receipt['extraction_signature'])
        first = frame.iloc[ix].initial_recording.to_numpy()
        ids = frame.iloc[ix].recording_id.to_numpy()
        for name, dest in [('targets.parquet', targets), ('compare.parquet', compare)]:
            table = pd.read_parquet(path / name)
            if not np.array_equal(table.recording_id, ids):
                raise ValueError(f'{name} ID alignment failed in shard {shard}')
            if initial_only:
                table = table.loc[first]
            dest.append(table)
    if len(signatures) != 1:
        raise ValueError('Acoustic shards came from different extractor revisions')
    left, right = [pd.concat(series, ignore_index=True, copy=False) for series in [targets, compare]]
    if not left.recording_id.equals(right.recording_id):
        raise ValueError('Expanded and ComParE recording alignment failed')
    return left.join(right.drop(columns='recording_id')), signatures.pop()


def feature_family(name):
    prefix, field = name.split('__', maxsplit=1)
    if prefix == 'quality':
        return 'Recording quality'
    if prefix == 'mfcc_delta':
        return 'Dynamic MFCC'
    if prefix == 'cepstral':
        return 'Cepstral prominence'
    if prefix == 'noise':
        return 'Band-specific noise'
    if prefix in ['f0_mod', 'loudness_mod']:
        if 'power' in field or 'relative_3_7' in field:
            return 'Modulation and tremor'
        return 'Nonlinear pitch and loudness dynamics'
    field = field.lower()
    if field.startswith(('pitch_valid', 'unvoiced_fraction', 'voicedsegments', 'meanvoicedsegment',
                         'stddevvoicedsegment', 'meanunvoicedsegment', 'stddevunvoicedsegment')):
        return 'Phonation stability'
    if 'jitter' in field or 'shimmer' in field:
        return 'Jitter and shimmer'
    if 'hnr' in field or 'nhr' in field or 'harmonic' in field:
        return 'Voice quality and periodicity'
    if 'mfcc' in field:
        return 'MFCC'
    if field.startswith(('f1', 'f2', 'f3', 'formant')):
        return 'Formants and resonance'
    if field.startswith('f0') or 'pitch' in field:
        return 'Fundamental frequency'
    if 'loudness' in field or 'rms' in field or 'pcm_rms' in field or 'equivalent' in field:
        return 'Loudness and energy'
    if field.endswith(('upleveltime', 'risingSlope'.lower(), 'fallingslope')) or 'duration' in field:
        return 'Temporal dynamics'
    return 'Spectral characteristics'


def design_table(table):
    names = [k for k in table if '__' in k]
    return table[names].replace([np.inf, -np.inf], np.nan)


def ranked(values):
    r = rankdata(values, axis=0, nan_policy='omit').astype(np.float32)
    valid = np.isfinite(r)
    count = valid.sum(axis=0)
    center = np.divide(np.nansum(r, axis=0), count, out=np.zeros(r.shape[1]), where=count > 0)
    x = np.where(valid, r - center, 0).astype(np.float32)
    scale = np.sqrt(np.sum(x * x, axis=0))
    return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)


def redundancy(values, names, batch=256):
    """Nearest absolute rank correlate using centered mean ranks for missing values."""
    r = ranked(values)
    active = np.any(r != 0, axis=0)
    rows = []
    for start in range(0, len(names), batch):
        stop = min(start + batch, len(names))
        cov = r[:, start:stop].T @ r
        cov[:, ~active] = 0
        cov[np.arange(stop - start), np.arange(start, stop)] = 0
        for offset, target in enumerate(names[start:stop]):
            i = np.argmax(np.abs(cov[offset]))
            value = float(np.clip(cov[offset, i], -1, 1))
            rows.append({'feature': target, 'family': feature_family(target),
                         'closest_feature': names[i] if value else '', 'spearman': value if value else np.nan,
                         'partners_at_abs_rho_0p95': int((np.abs(cov[offset]) >= .95).sum())})
    return pd.DataFrame(rows)


def audit(cfg, frame, fingerprint, out):
    w, signature = read_expanded(cfg, frame, fingerprint, out)
    x = design_table(w)
    val = frame.loc[frame.split.eq('val') & frame.initial_recording]
    training = frame.split.eq('train') & frame.initial_recording
    train_count = x.loc[training].notna().sum()
    finite_sd = x.loc[training].std()
    varied = (finite_sd > 0) & (train_count >= 3)
    destination = out / 'audit'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'DONE.json').unlink(missing_ok=True)
    availability = pd.DataFrame({'feature': x.columns, 'family': [feature_family(c) for c in x],
                                 'available_recordings': x.notna().sum().to_numpy(),
                                 'available_train_first': train_count.to_numpy(),
                                 'available_val_first': x.loc[val.index].notna().sum().to_numpy(),
                                 'eligible_for_probes': varied.to_numpy()})
    for diagnosis in ['pd', 'control']:
        take = training & frame.diagnosis.eq(diagnosis)
        availability[f'train_{diagnosis}_observed'] = x.loc[take].notna().sum().to_numpy()
        quantiles = x.loc[take].quantile([.1, .25, .5, .75, .9]).to_numpy().T
        for i, suffix in enumerate(['p10', 'p25', 'median', 'p75', 'p90']):
            availability[f'train_{diagnosis}_{suffix}'] = quantiles[:, i]
    write_table(w.loc[frame.initial_recording].reset_index(drop=True), destination / 'first.parquet')
    write_table(availability, destination / 'feature_coverage.csv')
    exemplars = ['praat_full__f0_mean_hz', 'praat_full__jitter_local', 'praat_full__shimmer_db',
                 'praat_full__hnr_db', 'cepstral__cpps_db', 'f0_mod__relative_3_7',
                 'f0_mod__ppe_bits', 'loudness_mod__relative_3_7', 'mfcc_delta__d1_01_iqr',
                 'spectral__mfcc_1_mean', 'spectral__centroid_hz_mean', 'quality__voiced_fraction',
                 'quality__contiguous_voiced_seconds', 'quality__clipping_fraction']
    chosen = [k for k in exemplars if k in x and varied[k]]
    ranks = ranked(x.loc[training, chosen].to_numpy(dtype=np.float32))
    correlation = pd.DataFrame(ranks.T @ ranks, index=chosen, columns=chosen)
    write_table(correlation.rename_axis('feature').reset_index(), destination / 'feature_heatmap.csv')
    candidates = availability.loc[availability.eligible_for_probes, 'feature'].tolist()
    write_table(redundancy(x.loc[training, candidates].to_numpy(dtype=np.float32), candidates),
                destination / 'feature_redundancy.csv')
    save_json(destination / 'DONE.json', {
        'manifest_sha256': fingerprint, 'extraction_signature': signature,
        'recordings': len(w), 'initial_train': int(training.sum()), 'initial_val': len(val),
        'features': len(x.columns), 'valid_features': len(candidates),
        'compare_columns': int(x.columns.str.startswith('compare__').sum()),
        'compare_errors': int(w.compare_status.ne('ok').sum()),
        'spectral_errors': int(w.spectral_status.ne('ok').sum()),
        'observed_reference_snr': int(x['quality__reference_snr_db'].notna().sum()),
        'test_labels_read': False,
    })
    print(f'Validated {len(candidates)} varying acoustic features on {len(w)} recordings', flush=True)
