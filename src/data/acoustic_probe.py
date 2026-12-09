"""Exact-span acoustic targets and validated readers for existing development caches."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.benchmark import digest
from src.data.frozen_protocol import common_windows

PRAAT_TARGETS = ('f0_mean_hz', 'f0_cv', 'pitch_valid_fraction', 'jitter_local', 'shimmer_db', 'hnr_db')
TARGETS = {
    'Pitch and voicing': (
        'praat__f0_mean_hz', 'praat__f0_cv', 'praat__pitch_valid_fraction',
        'egemaps__F0semitoneFrom27.5Hz_sma3nz_amean',
    ),
    'Perturbation': (
        'praat__jitter_local', 'praat__shimmer_db',
        'egemaps__jitterLocal_sma3nz_amean', 'egemaps__shimmerLocaldB_sma3nz_amean',
    ),
    'Harmonicity': ('praat__hnr_db', 'egemaps__HNRdBACF_sma3nz_amean'),
    'Spectral shape': (
        'egemaps__alphaRatioV_sma3nz_amean', 'egemaps__hammarbergIndexV_sma3nz_amean',
        'egemaps__spectralFluxV_sma3nz_amean', 'egemaps__mfcc1_sma3_amean',
    ),
    'Loudness': ('egemaps__loudness_sma3_amean', 'egemaps__loudness_sma3_stddevNorm'),
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def manifest(snapshot):
    path = snapshot / 'development_manifest.parquet'
    receipt = json.loads((snapshot / 'READY.json').read_text())
    fingerprint = sha256(path)
    if fingerprint != receipt['manifest_sha256'] or receipt['test_opened']:
        raise ValueError('Invalid development manifest provenance')
    columns = ['recording_id', 'participant_id', 'duplicate_component', 'diagnosis',
               'split', 'initial_recording', 'age', 'age_invalid', 'sex', 'phoneInfo',
               'appVersion', 'file_sha256', 'mono16k_sha256', 'waveform_path',
               'primary_sample_count', 'pitch_detected_s']
    frame = pd.read_parquet(path, columns=columns)
    if not frame.split.isin(['train', 'val']).all() or not frame.diagnosis.isin(['pd', 'control']).all():
        raise ValueError('Expected only resolved development rows')
    if frame.recording_id.duplicated().any() or len(frame) != receipt['retained']:
        raise ValueError('Development recording inventory mismatch')
    complete = frame[['participant_id', 'duplicate_component', 'initial_recording']].notna().all().all()
    initial = frame.groupby('participant_id').initial_recording.sum().eq(1).all()
    if not complete or not initial:
        raise ValueError('Invalid participant identities or canonical initial visits')
    if any(frame.groupby(col).split.nunique().gt(1).any()
           for col in ['participant_id', 'duplicate_component']):
        raise ValueError('Participant or duplicate component crosses development splits')
    frame['label'] = frame.diagnosis.eq('pd').astype(int)
    return frame.sort_values('recording_id').reset_index(drop=True), fingerprint


def load_wave(row):
    wave = np.load(row.waveform_path, allow_pickle=False)
    if wave.ndim != 1 or len(wave) != row.primary_sample_count:
        raise ValueError('Cached waveform does not match its declared span')
    return wave


@lru_cache(maxsize=1)
def local_smile(config_root, feature_set=None):
    import opensmile

    class LocalSmile(opensmile.Smile):
        @property
        def default_config_root(self):
            return config_root

    return LocalSmile(feature_set=feature_set or opensmile.FeatureSet.eGeMAPSv02,
                      feature_level=opensmile.FeatureLevel.Functionals, num_workers=1)


def extract_recording(row, pitch_config, config_root=None):
    """Describe full-context input and the exact windows behind pooled embeddings."""
    from extract_acoustic_features import praat, smile_extractor

    smile = local_smile(config_root) if config_root else smile_extractor()
    names = ['praat__' + k for k in PRAAT_TARGETS] + ['egemaps__' + k for k in smile.feature_names]
    if len(smile.feature_names) != 88:
        raise ValueError('Expected 88 eGeMAPSv02 functionals')
    wave = load_wave(row)
    output = []
    for context in ['full', 'matched_2s']:
        windows, info = common_windows(wave, context)
        vectors = []
        praat_errors = smile_errors = 0
        voiced_seconds = []
        for window in windows:
            try:
                measured, pitch = praat(window, 16000, pitch_config, prefix='praat__')
                voiced = float(np.count_nonzero(pitch.selected_array['frequency']) * pitch.dx)
            except (RuntimeError, ValueError):
                measured, voiced = {}, np.nan
                praat_errors += 1
            voiced_seconds.append(voiced)
            try:
                values = smile.process_signal(window, 16000).iloc[0]
                measured.update({'egemaps__' + key: value for key, value in values.items()})
            except (RuntimeError, ValueError):
                smile_errors += 1
            # Some openSMILE voiced functionals return finite default values without
            # voiced evidence. Keep unvoiced and all-frame descriptors available.
            if not np.isfinite(voiced) or voiced < 0.10:
                for key in names:
                    if (key.startswith('praat__') and key != 'praat__pitch_valid_fraction'
                            or key.startswith(('egemaps__F0', 'egemaps__jitter', 'egemaps__shimmer',
                                              'egemaps__HNR', 'egemaps__F1', 'egemaps__F2', 'egemaps__F3'))
                            or 'V_sma3nz' in key or 'VoicedSeg' in key):
                        measured[key] = np.nan
            vectors.append([measured.get(key, np.nan) for key in names])
        matrix = np.asarray(vectors, dtype=float)
        valid = np.isfinite(matrix)
        counts = valid.sum(axis=0)
        means = np.divide(np.where(valid, matrix, 0).sum(axis=0), counts,
                          out=np.full(len(names), np.nan), where=counts > 0)
        output.append({'recording_id': row.recording_id, 'context': context,
                       'windows': len(windows), 'span_seconds': info['real_samples'] / 16000,
                       'overlap_seconds': info['overlap_samples'] / 16000,
                       'mean_window_voiced_seconds': float(np.nanmean(voiced_seconds))
                       if np.isfinite(voiced_seconds).any() else np.nan,
                       'praat_errors': praat_errors, 'opensmile_errors': smile_errors,
                       **dict(zip(names, means))})
    return output


def cache_sources(cfg, protocol, hear, manifest_sha):
    sources = {}
    for name, spec in cfg['representations'].items():
        model, context = spec['model'], spec['context']
        if model == 'hear':
            root = hear / 'runs/frozen'
            provenance = json.loads((root / 'DONE.json').read_text())
            path = root / provenance['signature']
        else:
            root = protocol / 'runs' / model / context
            provenance = json.loads((root / 'provenance.json').read_text())
            done = json.loads((root / 'DONE.json').read_text())
            if (not done['encoder_unchanged'] or done['recordings'] <= 0
                    or done['test_labels_read'] or done['manifest_sha256'] != manifest_sha
                    or provenance['context'] != context):
                raise ValueError(f'Invalid completed embedding source for {name}')
            path = protocol / 'pooled_features' / model / context / provenance['signature']
        if provenance['manifest_sha256'] != manifest_sha or provenance['test_labels_read']:
            raise ValueError(f'Invalid embedding source for {name}')
        sources[name] = (path, provenance['signature'], spec['tap'])
    return sources


def load_vectors(row, sources):
    vectors = {}
    for name, (path, signature, tap) in sources.items():
        key = digest({'recording_id': row.recording_id, 'source': row.file_sha256,
                      'derived': row.mono16k_sha256, 'signature': signature})
        with np.load(path / (key + '.npz'), allow_pickle=False) as data:
            vector = data[tap]
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError(f'Invalid cached representation: {name}')
            vectors[name] = vector
    return vectors
