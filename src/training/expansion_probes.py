"""Cross-fitted acoustic reconstruction and dimension-wise rank associations."""
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import StandardScaler

from src.data.expansion_audit import feature_family, ranked
from src.training.acoustic_interpretability import observation_groups, participant_folds, representation_fit, ridge_predictions


def add_reference_f0(values, meta, fit):
    """Add sex-specific semitone offsets using only fitting controls."""
    hz = values['praat_full__f0_mean_hz'].where(values['praat_full__f0_mean_hz'] > 0)
    sex = meta.sex.to_numpy()
    controls = (meta.label.to_numpy() == 0) & np.isin(np.arange(len(meta)), fit)
    refs = pd.Series(hz.to_numpy()[controls], index=sex[controls]).groupby(level=0).median()
    reference = pd.Series(sex).where(pd.Series(sex).isin(['Male', 'Female'])).map(refs).to_numpy()
    result = values.copy(deep=False)
    result = result.assign(f0_reference__sex_offset_semitones=12 * np.log2(hz.to_numpy() / reference))
    return result


def folds(frame, fit, evaluate, seed):
    inner = list(participant_folds(frame.iloc[fit].reset_index(drop=True), seed))
    return [(fit[a], fit[b]) for a, b in inner] + [(fit, evaluate)]


def embedding_designs(z, frame, pairs, seed, nonlinear=False):
    designs = []
    for fit, evaluation in pairs:
        mapper = representation_fit(z[fit], frame.iloc[fit], seed)
        a, b = mapper.transform(z[fit]), mapper.transform(z[evaluation])
        if nonlinear:
            scaler = StandardScaler().fit(a)
            a, b = scaler.transform(a), scaler.transform(b)
            transform = RBFSampler(gamma=1 / a.shape[1], n_components=256, random_state=seed)
            a, b = transform.fit_transform(a), transform.transform(b)
        designs.append((fit, evaluation, a, b))
    return designs


def predict_targets(values, frame, designs, alpha=.1):
    """Fit inside each partition and retain target-specific missingness."""
    names = values.columns.tolist()
    predicted = np.full((len(frame), len(names)), np.nan, dtype=np.float32)
    actual = np.full_like(predicted, np.nan)
    for fit, evaluation, x, q in designs:
        y = add_reference_f0(values, frame, fit)
        v = y[names].to_numpy(dtype=float)
        ids = frame.participant_id.iloc[fit].to_numpy()
        actual[evaluation] = v[evaluation]
        for start in range(0, len(names), 512):
            block = slice(start, start + 512)
            z = ridge_predictions(x, v[fit, block], ids, q, np.asarray([alpha]))[0]
            predicted[evaluation, block] = z
    return actual, predicted


def reconstruction_scores(actual, predicted):
    valid = np.isfinite(actual) & np.isfinite(predicted)
    n = valid.sum(axis=0)
    obs = np.where(valid, actual, np.nan)
    est = np.where(valid, predicted, np.nan)
    safe_n = np.maximum(n, 1)
    diff = np.where(valid, actual - predicted, 0).astype(np.float64)
    av = np.where(valid, actual, 0).astype(np.float64)
    error = (diff * diff).sum(axis=0)
    centered = np.where(valid, av - av.sum(axis=0) / safe_n, 0)
    variance = (centered * centered).sum(axis=0)
    good = (n >= 3) & (variance > 0)
    r2 = 1 - np.divide(error, variance, out=np.full(len(n), np.nan), where=good)
    mae = np.divide(np.abs(diff).sum(axis=0), n, out=np.full(len(n), np.nan), where=n > 0)
    ra, rp = ranked(obs), ranked(est)
    rho = (ra * rp).sum(axis=0).astype(float)
    rho[(n < 3) | ~np.any(ra, axis=0) | ~np.any(rp, axis=0)] = np.nan
    return pd.DataFrame({'n': n, 'r2': r2, 'mae': mae, 'spearman': rho})


def study_probes(z, values, frame, fit, evaluate, seed, *, methods=('ridge', 'rbf')):
    order = folds(frame, fit, evaluate, seed) if len(methods) > 1 else [(fit, evaluate)]
    matched = frame.iloc[evaluate]['matched'].to_numpy()
    results = []
    linear = None
    for method in methods:
        designs = embedding_designs(z, frame, order, seed, nonlinear=method == 'rbf')
        actual, predicted = predict_targets(values, frame, designs)
        if method == 'ridge':
            linear = predicted
        for name, mask in [('All validation', np.ones(len(evaluate), dtype=bool)),
                           ('Age/sex matched', matched)]:
            if mask.sum() < 3:
                continue
            readout = reconstruction_scores(actual[evaluate][mask], predicted[evaluate][mask])
            results.append(readout.assign(feature=values.columns, method=method, stratum=name,
                                          family=[feature_family(k) for k in values]))
    return pd.concat(results, ignore_index=True), linear


def strongest_rank_association(z, pcs, targets):
    values = targets.to_numpy(dtype=np.float32)
    ar = np.full(values.shape[1], -1, dtype=int)
    pc = np.full(values.shape[1], -1, dtype=int)
    raw_rho = np.full(values.shape[1], np.nan)
    pc_rho = raw_rho.copy()
    for mask, columns in observation_groups(values):
        if mask.sum() < 3:
            continue
        y = ranked(values[mask][:, columns])
        nonconstant = np.any(y != 0, axis=0)
        if not nonconstant.any():
            continue
        subset = np.asarray(columns)[nonconstant]
        y = y[:, nonconstant]
        for design, indices, coefficients in [(z, ar, raw_rho), (pcs, pc, pc_rho)]:
            result = ranked(design[mask]).T @ y
            strongest = np.argmax(np.abs(result), axis=0)
            indices[subset] = strongest
            coefficients[subset] = np.clip(result[strongest, np.arange(len(subset))], -1, 1)
    return pd.DataFrame({'feature': targets.columns, 'embedding_axis_zero_based': ar,
                         'embedding_axis_spearman': raw_rho, 'pc_one_based': pc + 1,
                         'pc_spearman': pc_rho, 'family': [feature_family(k) for k in targets]})
