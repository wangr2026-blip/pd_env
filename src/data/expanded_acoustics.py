"""Additional acoustic measurements on the fixed, mono 16 kHz development span."""
import numpy as np
from scipy import linalg, signal
from scipy.fft import rfft, rfftfreq
import librosa
import parselmouth
from parselmouth.praat import call


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return list(zip(edges[::2], edges[1::2]))


def reference_snr_db(active, noise):
    """Power subtraction with an observed, same-gain noise-only reference."""
    if not len(active) or not len(noise):
        return np.nan
    py = np.mean(np.square(active, dtype=float))
    pn = np.mean(np.square(noise, dtype=float))
    if not 1e-12 < pn < py:
        return np.nan
    return float(10 * np.log10((py - pn) / pn))


def quality_features(y, sr, f0, times, step, qc):
    voiced = f0 > 0
    intervals = runs(voiced)
    stable = max((b - a for a, b in intervals), default=0) * step
    # Require two edge references outside pitch-tracked regions and a guard
    # interval. Untracked speech can resemble noise, so use strict level and
    # stationarity checks and retain coverage as a separate result.
    edge = int(.15 * sr)
    reference = np.empty(0)
    active = np.empty(0)
    if intervals and len(y) > 2 * edge:
        first, last = np.flatnonzero(voiced)[[0, -1]]
        if times[first] >= .20 and len(y) / sr - times[last] >= .20:
            edge_frames = np.r_[y[:edge], y[-edge:]].reshape(6, -1)
            powers = np.mean(edge_frames.astype(float) ** 2, axis=1)
            active = y[int(times[first] * sr):int(times[last] * sr)]
            if (len(active) and powers.min() > 1e-12 and powers.max() <= 4 * powers.min()
                    and powers.max() < .1 * np.mean(active.astype(float) ** 2)):
                reference = edge_frames.ravel()
    return {
        'quality__reference_snr_db': reference_snr_db(active, reference),
        'quality__reference_noise_seconds': len(reference) / sr,
        'quality__voiced_fraction': np.mean(voiced) if len(voiced) else np.nan,
        'quality__contiguous_voiced_seconds': min(float(stable), len(y) / sr),
        'quality__clipping_fraction': np.mean(np.abs(y) >= qc['clipping_amplitude']),
    }


def contour_features(contour, fs, name):
    """Operate on an uninterrupted, uniformly sampled contour."""
    fields = ('power_0p5_3', 'power_3_7', 'power_7_12', 'relative_3_7',
              'teager_abs_median', 'spectral_entropy', 'haar_1_energy',
              'haar_2_energy', 'haar_3_energy')
    result = {f'{name}__{key}': np.nan for key in fields}
    if len(contour) < 8:
        return result
    centered = contour - np.mean(contour)
    result[f'{name}__teager_abs_median'] = np.median(np.abs(
        centered[1:-1] ** 2 - centered[:-2] * centered[2:]))
    values = centered
    for level in range(1, 4):
        left, right = values[:len(values) // 2 * 2:2], values[1:len(values) // 2 * 2:2]
        result[f'{name}__haar_{level}_energy'] = np.mean((left - right) ** 2) / 2
        values = (left + right) / np.sqrt(2)
    if len(contour) / fs < 1.5:
        return result
    freq, psd = signal.periodogram(centered, fs=fs, window='hann', detrend='linear')
    df = fs / len(contour)
    bands = [('0p5_3', .5, 3), ('3_7', 3, 7), ('7_12', 7, 12)]
    powers = []
    for key, a, b in bands:
        val = float(psd[(freq >= a) & (freq < b)].sum() * df)
        result[f'{name}__power_{key}'] = val
        powers.append(val)
    if sum(powers) > 1e-12:
        result[f'{name}__relative_3_7'] = powers[1] / sum(powers)
    positive = psd[(freq >= .5) & (freq < 12) & (psd > 0)]
    if len(positive) > 1 and positive.sum() * df > 1e-12:
        p = positive / positive.sum()
        result[f'{name}__spectral_entropy'] = -np.sum(p * np.log(p))
    return result


def pitch_period_entropy(semitones, fs):
    """Covariance-method whitening and fixed-bin residual entropy (bits)."""
    order = max(2, int(round(.1 * fs)))
    if len(semitones) < max(4 * order, int(fs * .5)):
        return np.nan
    centered = semitones - semitones.mean()
    windows = np.lib.stride_tricks.sliding_window_view(centered, order + 1)
    design = windows[:, :-1]
    target = windows[:, -1]
    beta, _, _, _ = linalg.lstsq(design, target, lapack_driver='gelsy')
    resid = target - design @ beta
    counts = np.bincount(np.clip(np.floor(resid / .05 + .5), -100, 100).astype(int) + 100)
    p = counts[counts > 0] / len(resid)
    return float(-np.sum(p * np.log2(p)))


def dynamic_mfcc(y, sr, times, voiced):
    keys = [f'mfcc_delta__d{order}_{i + 1:02d}_{stat}' for order in [1, 2]
            for i in range(13) for stat in ['median', 'iqr', 'abs_median']]
    out = dict.fromkeys(keys, np.nan)
    if not len(times):
        return out
    hop = sr // 100
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=hop, n_mels=40)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    frame_times = np.arange(mfcc.shape[1]) * hop / sr
    mask = np.interp(frame_times, times, voiced.astype(float), left=0, right=0) > .5
    # Regression windows stay inside each voiced run. Edges, including silent
    # gaps, never supply samples to a retained derivative.
    blocks = [mfcc[:, a:b] for a, b in runs(mask) if b - a >= 9]
    if not blocks:
        return out
    for order in [1, 2]:
        d = np.concatenate([librosa.feature.delta(x, width=9, order=order)[:, 4:-4] for x in blocks], axis=1)
        q25, median, q75 = np.quantile(d, [.25, .5, .75], axis=1)
        for i in range(13):
            prefix = f'mfcc_delta__d{order}_{i + 1:02d}'
            out.update({prefix + '_median': median[i], prefix + '_iqr': q75[i] - q25[i],
                        prefix + '_abs_median': np.median(np.abs(d[i]))})
    return out


def cpps_gne(voiced_wave, sr):
    result = {'cepstral__cpps_db': np.nan, 'noise__gne_1000': np.nan}
    if len(voiced_wave) < sr // 2:
        return result
    sound = parselmouth.Sound(voiced_wave, sampling_frequency=sr)
    try:
        gram = call(sound, 'To PowerCepstrogram', 60, .002, 5000, 50)
        result['cepstral__cpps_db'] = call(gram, 'Get CPPS', False, .01, .001,
                                            60, 500, .05, 'Parabolic', .001, 0,
                                            'Straight', 'Robust')
    except parselmouth.PraatError:
        pass
    try:
        matrix = call(sound, 'To Harmonicity (gne)', 500, 4500, 1000, 80)
        lower = matrix.values[np.tril_indices(matrix.values.shape[0], k=-1)]
        valid = lower[np.isfinite(lower) & (lower > 0) & (lower <= 1)]
        if len(valid):
            result['noise__gne_1000'] = float(valid.max())
    except parselmouth.PraatError:
        pass
    return result


def band_noise(y, sr):
    """VFER-style high/low band measures without source separation claims."""
    keys = ['noise__vfer_style_energy_ratio_db', 'noise__vfer_style_teager_ratio_db',
            'noise__vfer_style_entropy_low', 'noise__vfer_style_entropy_high']
    result = dict.fromkeys(keys, np.nan)
    if len(y) < sr // 2:
        return result
    spectrum = rfft(y.astype(float) * signal.windows.hann(len(y)))
    freq = rfftfreq(len(y), 1 / sr)
    in_band = [(freq >= 500) & (freq < 2500), (freq >= 2500) & (freq < 6000)]
    power = np.abs(spectrum) ** 2
    energy = np.array([power[m].sum() for m in in_band])
    nonlinear = np.array([(power[m] * np.sin(2 * np.pi * freq[m] / sr) ** 2).sum() for m in in_band])
    for key, values in zip(keys[:2], [energy, nonlinear]):
        if min(values) > max(values) * 1e-12 and max(values) > 0:
            result[key] = 10 * np.log10(values[1] / values[0])
    for key, mask, total in zip(keys[2:], in_band, energy):
        if total > 0:
            p = power[mask] / total
            p = p[p > 0]
            result[key] = -np.sum(p * np.log2(p))
    return result


def expanded_measurements(y, sr, pitch, qc):
    f0 = pitch.selected_array['frequency']
    times = pitch.xs()
    intervals = runs(f0 > 0)
    start, stop = max(intervals, key=lambda r: r[1] - r[0], default=(0, 0))
    hz = f0[start:stop]
    st = 12 * np.log2(hz / 130.8128)
    if len(hz):
        a = max(0, int((times[start] - pitch.dx / 2) * sr))
        b = min(len(y), int((times[stop - 1] + pitch.dx / 2) * sr))
        voiced_wave = y[a:b]
        radius = int(sr * .015)
        locations = np.rint(times[start:stop] * sr).astype(int)
        lo = np.maximum(0, locations - radius)
        hi = np.minimum(len(y), locations + radius)
        energy = np.r_[0., np.cumsum(np.square(y, dtype=float))]
        loud = 10 * np.log10(np.maximum((energy[hi] - energy[lo]) / (hi - lo), 1e-12))
    else:
        voiced_wave = np.empty(0)
        loud = np.empty(0)
    return {**quality_features(y, sr, f0, times, pitch.dx, qc),
            **dynamic_mfcc(y, sr, times, f0 > 0),
            **contour_features(st, 1 / pitch.dx, 'f0_mod'),
            **contour_features(loud, 1 / pitch.dx, 'loudness_mod'),
            'f0_mod__ppe_bits': pitch_period_entropy(st, 1 / pitch.dx),
            **cpps_gne(voiced_wave, sr), **band_noise(voiced_wave, sr)}
