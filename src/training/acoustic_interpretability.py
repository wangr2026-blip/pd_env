"""Participant-held-out acoustic recoverability and diagnostic value."""
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mpower_common import save_json, write_table
from src.data.acoustic_probe import TARGETS
from src.data.frozen_protocol import participant_weights

TARGET_NAMES = [target for names in TARGETS.values() for target in names]
FAMILY = {target: family for family, names in TARGETS.items() for target in names}
ALPHAS = np.array([0.001, 0.01, 0.1, 1.0])


def read_pairs(frame, cfg, root, fingerprint):
    tables = []
    vectors = {name: [] for name in cfg['representations']}
    signatures = set()
    for shard, rows in enumerate(np.array_split(np.arange(len(frame)), cfg['feature_shards'])):
        part = root / 'features' / f'{shard:03d}'
        receipt = json.loads((part / 'DONE.json').read_text())
        if (receipt['manifest_sha256'] != fingerprint or receipt['shard'] != shard
                or receipt['count'] != len(rows)):
            raise ValueError('Feature shard receipt is incompatible')
        signatures.add(receipt['signature'])
        table = pd.read_parquet(part / 'features.parquet')
        ids = frame.iloc[rows].recording_id.to_numpy()
        for context in ['full', 'matched_2s']:
            subset = table.loc[table.context.eq(context)]
            if not np.array_equal(subset.recording_id, ids):
                raise ValueError(f'Shard {shard}: target order or coverage changed')
        tables.append(table)
        with np.load(part / 'vectors.npz', allow_pickle=False) as data:
            if data['signature'].item() != receipt['signature'] or not np.array_equal(data['recording_ids'], ids):
                raise ValueError(f'Shard {shard}: embedding order or signature changed')
            for name in vectors:
                if not np.isfinite(data[name]).all() or data[name].ndim != 2:
                    raise ValueError(f'Shard {shard}: invalid {name} vectors')
                vectors[name].append(data[name])
    if len(signatures) != 1:
        raise ValueError('Feature shards have different provenance')
    table = pd.concat(tables, ignore_index=True)
    targets = {context: table.loc[table.context.eq(context)].reset_index(drop=True)
               for context in ['full', 'matched_2s']}
    if any(set(TARGET_NAMES) - set(t.columns) for t in targets.values()):
        raise ValueError('Extracted descriptor names differ from the declared panel')
    return targets, {name: np.concatenate(values) for name, values in vectors.items()}, signatures.pop()


def participant_folds(frame, seed):
    first = frame.loc[frame.initial_recording]
    group = first.duplicate_component
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    for fit, evaluate in splitter.split(first, first.label, group):
        fitting = frame.participant_id.isin(first.iloc[fit].participant_id).to_numpy()
        held = frame.participant_id.isin(first.iloc[evaluate].participant_id).to_numpy()
        if (fitting & held).any() or not (fitting | held).all():
            raise ValueError('Invalid participant fold')
        yield np.flatnonzero(fitting), np.flatnonzero(held)


def nuisance_data(frame):
    age = pd.to_numeric(frame.age, errors='coerce').where(
        ~frame.age_invalid.astype('boolean').fillna(False)).where(lambda x: x.between(18, 100)) / 100
    return pd.DataFrame({'age': age, 'age_squared': age ** 2, 'age_cubed': age ** 3,
                         'duration_s': frame.primary_sample_count / 16000,
                         'sex': frame.sex.fillna('Missing').astype(str),
                         'device': frame.phoneInfo.fillna('Missing').astype(str),
                         'app': frame.appVersion.fillna('Missing').astype(str)})


def nuisance_fit(frame, include_duration=True):
    nums = ['age', 'age_squared', 'age_cubed']
    if include_duration:
        nums.append('duration_s')
    return ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median', add_indicator=True,
                                               keep_empty_features=True), StandardScaler()), nums),
        ('category', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=10,
                                   sparse_output=False), ['sex', 'device', 'app']),
    ]).fit(frame)


def representation_fit(embedding, frame, seed):
    # Learn the transforms from one canonical visit per fitting participant.
    first = embedding[frame.initial_recording.to_numpy()]
    scaler = StandardScaler().fit(first)
    pca = PCA(n_components=min(96, len(first) - 1, first.shape[1]),
              svd_solver='randomized', random_state=seed).fit(scaler.transform(first))
    return make_pipeline(scaler, pca)


def observation_groups(y):
    groups = {}
    for j in range(y.shape[1]):
        mask = np.isfinite(y[:, j])
        groups.setdefault(mask.tobytes(), (mask, []))[1].append(j)
    return groups.values()


def ridge_predictions(x, y, ids, xval, alphas):
    """Reuse a weighted decomposition for targets with the same observation mask."""
    out = np.full((len(alphas), len(xval), y.shape[1]), np.nan)
    for mask, targets in observation_groups(y):
        if not mask.any():
            continue
        weights = participant_weights(ids[mask])
        observed = y[mask][:, targets]
        center_y = np.average(observed, axis=0, weights=weights)
        if x.shape[1] == 0:
            out[:, :, targets] = center_y
            continue
        actual = x[mask]
        center_x = np.average(actual, axis=0, weights=weights)
        xw = (actual - center_x) * np.sqrt(weights[:, None])
        yw = (observed - center_y) * np.sqrt(weights[:, None])
        values, basis = np.linalg.eigh(xw.T @ xw)
        rhs = basis.T @ (xw.T @ yw)
        val_basis = (xval - center_x) @ basis
        for i, alpha in enumerate(alphas):
            beta = rhs / (np.maximum(values, 0)[:, None] + alpha * weights.sum())
            out[i, :, targets] = (val_basis @ beta + center_y).T
    return out


def shuffling_target(y, people, seed):
    """Break pairing at participant level while preserving each target's validity mask."""
    rng = np.random.default_rng(seed)
    randomized = np.full_like(y, np.nan)
    for j in range(y.shape[1]):
        valid = np.isfinite(y[:, j])
        ids = people[valid]
        donors = pd.Series(y[valid, j], index=ids).groupby(level=0).mean()
        if len(donors) < 2:
            continue
        order = rng.permutation(len(donors))
        paired = pd.Series(donors.to_numpy()[np.roll(order, 1)], index=donors.index[order])
        randomized[valid, j] = paired.loc[ids].to_numpy()
    return randomized


def probe(embedding, frame, targets, seed):
    train = frame.split.eq('train').to_numpy()
    val = frame.split.eq('val').to_numpy() & frame.initial_recording.to_numpy()
    train_frame = frame.loc[train].reset_index(drop=True)
    xtr, xv = embedding[train], embedding[val]
    ytr, yv = targets[train], targets[val]
    ids = train_frame.participant_id.to_numpy()
    nuisance = nuisance_data(frame)
    nt, nv = nuisance.loc[train].reset_index(drop=True), nuisance.loc[val]
    offsets = {'Embedding': [], 'Nuisance': [], 'Nuisance + embedding': []}
    oof = np.full((len(ALPHAS), len(train_frame), targets.shape[1]), np.nan)
    for fit, held in participant_folds(train_frame, seed):
        repr_model = representation_fit(xtr[fit], train_frame.iloc[fit], seed)
        nmodel = nuisance_fit(nt.iloc[fit])
        xp, xh = repr_model.transform(xtr[fit]), repr_model.transform(xtr[held])
        np_fit, np_held = nmodel.transform(nt.iloc[fit]), nmodel.transform(nt.iloc[held])
        designs = {'Embedding': (xp, xh), 'Nuisance': (np_fit, np_held),
                   'Nuisance + embedding': (np.column_stack([np_fit, xp]), np.column_stack([np_held, xh]))}
        for name, (xf, xh) in designs.items():
            predictions = ridge_predictions(xf, ytr[fit], ids[fit], xh, ALPHAS)
            held_initial = train_frame.initial_recording.iloc[held].to_numpy()
            observed = ytr[held][held_initial]
            squared = (predictions[:, held_initial] - observed[None]) ** 2
            counts = np.isfinite(squared).sum(axis=1)
            offsets[name].append(np.divide(np.nansum(squared, axis=1), counts,
                                            out=np.full(counts.shape, np.inf), where=counts > 0))
            if name == 'Embedding':
                oof[:, held] = predictions
    chosen = {name: np.argmin(np.sum(scores, axis=0), axis=0) for name, scores in offsets.items()}
    xmodel = representation_fit(xtr, train_frame, seed)
    nmodel = nuisance_fit(nt)
    xe, ve = xmodel.transform(xtr), xmodel.transform(xv)
    xn, vn = nmodel.transform(nt), nmodel.transform(nv)
    empty = np.empty((len(xe), 0)), np.empty((len(ve), 0))
    designs = {
        'Training mean': (*empty, ytr, np.zeros(targets.shape[1], dtype=int)),
        'Embedding': (xe, ve, ytr, chosen['Embedding']),
        'Nuisance': (xn, vn, ytr, chosen['Nuisance']),
        'Nuisance + embedding': (np.column_stack([xn, xe]), np.column_stack([vn, ve]), ytr,
                                 chosen['Nuisance + embedding']),
        'Shuffled participants': (xe, ve, shuffling_target(ytr, ids, seed), chosen['Embedding']),
    }
    predictions = {key: ridge_predictions(x, y, ids, v, ALPHAS)[index, :, np.arange(targets.shape[1])].T
                   for key, (x, v, y, index) in designs.items()}
    return {'predictions': predictions, 'actual': yv, 'validation': frame.loc[val],
            'chosen': chosen, 'training_oof': oof[chosen['Embedding'], :, np.arange(targets.shape[1])].T,
            'train_targets': ytr, 'train_frame': train_frame}


def bootstrap_groups(groups, replicates, seed):
    groups = np.asarray(groups)
    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(
        np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))]),
        minlength=len(groups)) for _ in range(replicates)], dtype=np.float64)


def r2_and_ci(y, predictions, weights):
    correct = np.isfinite(y) & np.isfinite(predictions)
    if correct.sum() < 3 or np.var(y[correct]) == 0:
        return np.nan, np.nan, np.nan
    y = y[correct]
    squared = (y - predictions[correct]) ** 2
    w = weights[:, correct]
    n = w.sum(axis=1)
    variance = (w @ (y ** 2)) - np.divide((w @ y) ** 2, n, out=np.zeros_like(n), where=n > 0)
    ratios = np.divide(w @ squared, variance, out=np.full(len(w), np.nan), where=variance > 1e-12)
    finite = 1 - ratios[np.isfinite(ratios)]
    if not len(finite):
        return 1 - squared.sum() / ((y - y.mean()) ** 2).sum(), np.nan, np.nan
    return 1 - squared.sum() / ((y - y.mean()) ** 2).sum(), *np.quantile(finite, [.025, .975])


def summarize_probes(result, representation, group, replicates, seed, stratum='All validation'):
    y = result['actual']
    weights = bootstrap_groups(result['validation'].duplicate_component, replicates, seed)
    rows = []
    for control, pred in result['predictions'].items():
        for j, name in enumerate(TARGET_NAMES):
            valid = np.isfinite(y[:, j]) & np.isfinite(pred[:, j])
            actual, predicted = y[valid, j], pred[valid, j]
            r2, low, high = r2_and_ci(y[:, j], pred[:, j], weights)
            rho = (np.corrcoef(rankdata(actual), rankdata(predicted))[0, 1]
                   if len(actual) >= 3 and np.std(actual) > 0 and np.std(predicted) > 1e-12 else np.nan)
            rows.append({'representation': representation, 'context': group, 'feature': name,
                         'family': FAMILY[name], 'probe': control, 'stratum': stratum, 'validation_n': int(valid.sum()),
                         'training_observed': int(np.isfinite(result['train_targets'][:, j]).sum()),
                         'r2': r2, 'ci_low': low, 'ci_high': high,
                         'mae': np.abs(actual - predicted).mean() if len(actual) else np.nan,
                         'spearman': rho,
                         'alpha': ALPHAS[result['chosen'][control][j]] if control in result['chosen'] else np.nan})
    return rows


def coverage(frame, acoustic):
    rows = []
    qc = np.where(frame.pitch_detected_s.ge(1), 'At least 1 s voiced in source QC', 'Below 1 s or missing in source QC')
    strata = [('All development', np.ones(len(frame), dtype=bool)),
              ('Initial validation', frame.split.eq('val') & frame.initial_recording),
              ('PD', frame.label.eq(1)), ('Control', frame.label.eq(0))]
    strata += [(k, qc == k) for k in np.unique(qc)]
    for context, t in acoustic.items():
        for label, mask in strata:
            part = t.loc[mask]
            for target in [col for col in t if col.startswith(('praat__', 'egemaps__'))]:
                valid = np.isfinite(part[target])
                rows.append({'context': context, 'stratum': label, 'feature': target,
                             'family': FAMILY.get(target, 'Additional eGeMAPS'),
                             'recordings': len(part), 'valid_recordings': int(valid.sum()),
                             'participants': int(frame.loc[part.index, 'participant_id'].nunique()),
                             'valid_participants': int(frame.loc[part.index[valid], 'participant_id'].nunique())})
    return pd.DataFrame(rows)


def overlap(frame, seed):
    age = pd.to_numeric(frame.age, errors='coerce').where(~frame.age_invalid.astype('boolean').fillna(False))
    common = frame.loc[age.between(50, 80) & frame.sex.isin(['Male', 'Female'])].copy()
    common['age_band'] = np.minimum((age.loc[common.index] - 50) // 5, 5)
    selected = []
    random = np.random.default_rng(seed)
    for _, cell in common.groupby(['age_band', 'sex'], sort=True):
        counts = cell.label.value_counts()
        if len(counts) == 2:
            for _, label in cell.groupby('label'):
                selected.extend(random.choice(label.index, size=counts.min(), replace=False))
    return frame.index.isin(selected)


def predictive_metrics(y, p):
    return {'auroc': roc_auc_score(y, p), 'average_precision': average_precision_score(y, p),
            'log_loss': log_loss(y, p, labels=[0, 1]), 'brier': np.mean((y - p) ** 2)}


def bootstrap_diagnostic_metrics(y, probabilities, weights):
    order = np.argsort(probabilities, kind='stable')
    scores = probabilities[order]
    changes = np.r_[0, np.flatnonzero(np.diff(scores)) + 1]
    positive = np.add.reduceat(weights[:, order] * y[order], changes, axis=1)
    negative = np.add.reduceat(weights[:, order] * (1 - y[order]), changes, axis=1)
    p_total = positive.sum(axis=1)
    n_total = negative.sum(axis=1)
    before = negative.cumsum(axis=1) - negative
    auroc = (positive * (before + .5 * negative)).sum(axis=1) / (p_total * n_total)
    positives_desc = positive[:, ::-1]
    cumulative_pos = positives_desc.cumsum(axis=1)
    cumulative_all = (positive + negative)[:, ::-1].cumsum(axis=1)
    precision = np.divide(cumulative_pos, cumulative_all, out=np.zeros_like(cumulative_pos, dtype=float),
                          where=cumulative_all > 0)
    average_precision = (precision * positives_desc).sum(axis=1) / p_total
    brier = (weights @ ((y - probabilities) ** 2)) / weights.sum(axis=1)
    return {'auroc': auroc, 'average_precision': average_precision, 'brier': brier}


def compare_predictions(frame, predictions, pairs, seed, replicates):
    subsets = {'All validation': np.ones(len(frame), dtype=bool),
               'Age/sex matched validation': overlap(frame, seed)}
    metrics, deltas = [], []
    for stratum, mask in subsets.items():
        y = frame.label.to_numpy()[mask]
        if len(np.unique(y)) != 2:
            continue
        grouped = bootstrap_groups(frame.duplicate_component.to_numpy()[mask], replicates, seed)
        ps = {name: p[mask] for name, p in predictions.items()}
        values = {name: predictive_metrics(y, p) for name, p in ps.items()}
        metrics.extend({'stratum': stratum, 'pipeline': name, 'n': len(y), 'pd_n': int(y.sum()), **value}
                       for name, value in values.items())
        usable = (grouped[:, y == 0].sum(axis=1) > 0) & (grouped[:, y == 1].sum(axis=1) > 0)
        distribution = {name: bootstrap_diagnostic_metrics(y, p, grouped[usable])
                        for name, p in ps.items()}
        for arm, reference in pairs:
            for metric in ['auroc', 'average_precision', 'brier']:
                samples = distribution[arm][metric] - distribution[reference][metric]
                low, high = np.quantile(samples, [.025, .975]) if len(samples) else (np.nan, np.nan)
                deltas.append({'stratum': stratum, 'pipeline': arm, 'reference': reference, 'metric': metric,
                               'delta': values[arm][metric] - values[reference][metric],
                               'ci_low': low, 'ci_high': high})
    return pd.DataFrame(metrics), pd.DataFrame(deltas)


def diagnostic_head(x, y, weights, regularization):
    model = LogisticRegression(C=regularization, max_iter=2000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y, sample_weight=weights)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            return LogisticRegression(C=regularization, solver='newton-cholesky', max_iter=100).fit(
                x, y, sample_weight=weights)
    return model


def diagnosis(frame, acoustic, embeddings, cfg):
    train = frame.split.eq('train').to_numpy()
    val = frame.split.eq('val').to_numpy() & frame.initial_recording.to_numpy()
    train_frame = frame.loc[train].reset_index(drop=True)
    y = train_frame.label.to_numpy()
    nuisance = nuisance_data(frame)
    nt, nv = nuisance.loc[train].reset_index(drop=True), nuisance.loc[val]
    acoustic_inputs = {context: t.filter(regex='^(egemaps|praat)__').to_numpy()
                       for context, t in acoustic.items()}
    block_inputs = {**{f'Acoustics ({k})': v for k, v in acoustic_inputs.items()}, **embeddings}
    presence = np.column_stack([np.isfinite(acoustic_inputs[k]) for k in ['full', 'matched_2s']])
    block_inputs['Acoustic availability only'] = presence.astype(np.float32)
    training_blocks = {key: matrix[train] for key, matrix in block_inputs.items()}
    validation_blocks = {key: matrix[val] for key, matrix in block_inputs.items()}
    arms = {key: [key] for key in block_inputs}
    pairs = []
    for name in embeddings:
        context = cfg['representations'][name]['context']
        key = f'{name} + acoustics'
        arms[key] = [name, f'Acoustics ({context})']
        pairs.append((key, name))
    demographics = 'Demographics and device'
    conditional = {f'{key} + demographics and device': [demographics, *blocks]
                   for key, blocks in arms.items() if key != 'Acoustic availability only'}
    arms.update({demographics: [demographics], **conditional})
    pairs.extend((key, demographics) for key in conditional)
    grid = [.01, .1, 1.]

    def designs(fit, held):
        first = train_frame.initial_recording.iloc[fit].to_numpy()
        result = {}
        for name, matrix in training_blocks.items():
            a = matrix[fit]
            b = matrix[held] if held is not None else validation_blocks[name]
            if name in embeddings:
                transform = representation_fit(a, train_frame.iloc[fit], cfg['seed'])
                a, b = transform.transform(a), transform.transform(b)
            imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit(a[first])
            a, b = imputer.transform(a), imputer.transform(b)
            scaler = StandardScaler().fit(a[first])
            result[name] = scaler.transform(a), scaler.transform(b)
        nmodel = nuisance_fit(nt.iloc[fit[first]], include_duration=False)
        a = nmodel.transform(nt.iloc[fit])
        b = nmodel.transform(nt.iloc[held]) if held is not None else nmodel.transform(nv)
        scaler = StandardScaler().fit(a[first])
        result[demographics] = scaler.transform(a), scaler.transform(b)
        return result

    scores = {key: np.zeros(len(grid)) for key in arms}
    for fold, (fit, held) in enumerate(participant_folds(train_frame, cfg['seed']), 1):
        print(f'Diagnosis training fold {fold}: {len(fit)} visits', flush=True)
        held_initial = held[train_frame.initial_recording.iloc[held].to_numpy()]
        transformed = designs(fit, held_initial)
        weights = participant_weights(train_frame.participant_id.iloc[fit].to_numpy())
        for key, blocks in arms.items():
            x = np.column_stack([transformed[b][0] for b in blocks])
            v = np.column_stack([transformed[b][1] for b in blocks])
            for i, value in enumerate(grid):
                fitted = diagnostic_head(x, y[fit], weights, value)
                scores[key][i] += roc_auc_score(y[held_initial], fitted.predict_proba(v)[:, 1])
    transformed = designs(np.arange(len(train_frame)), None)
    weights = participant_weights(train_frame.participant_id.to_numpy())
    probabilities = {}
    chosen = {}
    for key, blocks in arms.items():
        x = np.column_stack([transformed[b][0] for b in blocks])
        v = np.column_stack([transformed[b][1] for b in blocks])
        chosen[key] = grid[np.argmax(scores[key])]
        fitted = diagnostic_head(x, y, weights, chosen[key])
        probabilities[key] = fitted.predict_proba(v)[:, 1]
    metrics, deltas = compare_predictions(frame.loc[val], probabilities, pairs, cfg['seed'],
                                          cfg['bootstrap_replicates'])
    metrics['selected_C'] = metrics.pipeline.map(chosen)
    return metrics, deltas


def paired_recoverability(result, representation, context, cfg):
    """Increment in held-out R² over the nuisance probe, paired on observed targets."""
    y = result['actual']
    a = result['predictions']['Nuisance']
    b = result['predictions']['Nuisance + embedding']
    groups = result['validation'].duplicate_component.to_numpy()
    weights = bootstrap_groups(groups, cfg['bootstrap_replicates'], cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    rows = []
    for j, name in enumerate(TARGET_NAMES):
        mask = np.isfinite(y[:, j]) & np.isfinite(a[:, j]) & np.isfinite(b[:, j])
        actual = y[mask, j]
        diff = (actual - a[mask, j]) ** 2 - (actual - b[mask, j]) ** 2
        if len(actual) < 3 or np.var(actual) == 0:
            continue
        w = weights[:, mask]
        n = w.sum(axis=1)
        variance = (w @ (actual ** 2)) - np.divide((w @ actual) ** 2, n, out=np.zeros_like(n), where=n > 0)
        delta = (w @ diff)[variance > 1e-12] / variance[variance > 1e-12]
        low, high = np.quantile(delta, [.025, .975]) if len(delta) else (np.nan, np.nan)
        group_diff = pd.Series(diff).groupby(groups[mask]).sum().to_numpy()
        signs = rng.choice([-1., 1.], size=(1999, len(group_diff)))
        p = (1 + (np.abs(signs @ group_diff) >= abs(group_diff.sum())).sum()) / 2000
        rows.append({'representation': representation, 'context': context, 'feature': name,
                     'family': FAMILY[name], 'validation_n': len(actual),
                     'delta_r2': diff.sum() / ((actual - actual.mean()) ** 2).sum(),
                     'ci_low': low, 'ci_high': high, 'p_value': p})
    return rows


def fdr(table):
    from scipy.stats import false_discovery_control
    if len(table):
        table['q_value'] = false_discovery_control(table.p_value.to_numpy(), method='bh')
    return table


def observed_scores(actual, predicted):
    scores = []
    for a, p in zip(actual.T, predicted.T):
        mask = np.isfinite(a) & np.isfinite(p)
        a, p = a[mask], p[mask]
        scores.append(1 - np.mean((a - p) ** 2) / np.var(a)
                      if len(a) > 3 and np.var(a) > 0 else np.nan)
    return np.asarray(scores)


def reliance(frame, embeddings, targets, probing, cfg, name='HeAR'):
    """Direct fixed-head sensitivity to a train-estimated acoustic subspace."""
    train_first = probing['train_frame'].initial_recording.to_numpy()
    oof = observed_scores(probing['train_targets'][train_first], probing['training_oof'][train_first])
    family_scores = {family: float(np.nanmean(oof[[FAMILY[k] == family for k in TARGET_NAMES]]))
                     for family in TARGETS if np.isfinite(oof[[FAMILY[k] == family for k in TARGET_NAMES]]).any()}
    if not family_scores or max(family_scores.values()) <= 0:
        return pd.DataFrame(), {'status': 'Insufficient training-fold acoustic recoverability'}
    family = max(family_scores, key=family_scores.get)
    chosen = [j for j, target in enumerate(TARGET_NAMES) if FAMILY[target] == family and oof[j] > 0]
    initial = frame.initial_recording.to_numpy()
    first = frame.loc[initial].reset_index(drop=True)
    tr = first.split.eq('train').to_numpy()
    matrix = embeddings[initial]
    known = targets[initial][:, chosen]
    transform = representation_fit(matrix[tr], first.loc[tr], cfg['seed'])
    unscaled = transform.transform(matrix)
    center = StandardScaler().fit(unscaled[tr])
    x = center.transform(unscaled)
    betas = []
    for column in known[tr].T:
        observed = np.isfinite(column)
        z = x[tr][observed]
        z = z - z.mean(axis=0)
        y = column[observed] - column[observed].mean()
        betas.append(np.linalg.solve(z.T @ z + .1 * len(z) * np.eye(z.shape[1]), z.T @ y))
    u, singular, _ = np.linalg.svd(np.stack(betas, axis=1), full_matrices=False)
    q = u[:, singular > singular[0] * 1e-8]
    if not q.shape[1]:
        return pd.DataFrame(), {'status': 'Acoustic direction had rank zero'}
    fixed = LogisticRegression(C=.1, max_iter=2000).fit(x[tr], first.loc[tr, 'label'])
    rng = np.random.default_rng(cfg['seed'])
    controls = [np.linalg.qr(rng.normal(size=q.shape))[0] for _ in range(20)]
    projections = [('Acoustic removal', q)] + [(f'Random removal {i + 1:02d}', u) for i, u in enumerate(controls)]
    base = fixed.predict_proba(x[~tr])[:, 1]
    predictions = {'Fixed classifier': base}
    paired = []
    decodability = {}
    validation = first.loc[~tr]
    strata = {'All validation': np.ones(len(validation), dtype=bool),
              'Age/sex matched validation': overlap(validation, cfg['seed'])}
    for label, direction in [('Fixed classifier', np.empty((x.shape[1], 0))), *projections]:
        reduced = x - (x @ direction) @ direction.T
        clean = ridge_predictions(reduced[tr], known[tr], first.loc[tr, 'participant_id'].to_numpy(),
                                  reduced[~tr], np.array([.1]))[0]
        for stratum, mask in strata.items():
            if mask.any():
                decoded = observed_scores(known[~tr][mask], clean[mask])
                finite = decoded[np.isfinite(decoded)]
                decodability[stratum, label] = float(finite.mean()) if len(finite) else np.nan
        if label != 'Fixed classifier':
            predictions[label] = fixed.predict_proba(reduced[~tr])[:, 1]
            if label == 'Acoustic removal':
                paired.append((label, 'Fixed classifier'))
    metrics, differences = compare_predictions(first.loc[~tr], predictions, paired, cfg['seed'],
                                               cfg['bootstrap_replicates'])
    metrics['acoustic_mean_r2'] = [decodability[row.stratum, row.pipeline] for row in metrics.itertuples()]
    return metrics, {'status': 'complete', 'representation': name, 'family': family,
                     'training_oof_family_r2': family_scores[family], 'rank': q.shape[1],
                     'targets': [TARGET_NAMES[j] for j in chosen],
                     'paired_sensitivity': differences.to_dict('records')}


def cohort_table(frame):
    rows = []
    for split in ['train', 'val']:
        for diagnosis, group in frame.loc[frame.split.eq(split)].groupby('diagnosis'):
            rows.append({'split': split, 'diagnosis': diagnosis, 'recordings': len(group),
                         'participants': group.participant_id.nunique(),
                         'initial_visits': int(group.initial_recording.sum()),
                         'source_voicing_below_1s': int((~group.pitch_detected_s.ge(1)).sum()),
                         'missing_age_or_sex': int((group.age.isna() | ~group.sex.isin(['Male', 'Female'])).sum())})
    return pd.DataFrame(rows)


def analyze(frame, cfg, out, fingerprint, smoke):
    acoustic, embeddings, signature = read_pairs(frame, cfg, out, fingerprint)
    output = out / 'aggregate'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'DONE.json').unlink(missing_ok=True)
    write_table(cohort_table(frame), output / 'cohort.csv')
    write_table(coverage(frame, acoustic), output / 'coverage.csv')
    probes, gains = [], []
    for name, model in cfg['representations'].items():
        context = model['context']
        print(f'Acoustic probes: {name} ({context})', flush=True)
        targets = acoustic[context][TARGET_NAMES].to_numpy(dtype=float)
        result = probe(embeddings[name], frame, targets, cfg['seed'])
        probes += summarize_probes(result, name, context, cfg['bootstrap_replicates'], cfg['seed'])
        matched = overlap(result['validation'], cfg['seed'])
        if matched.any():
            matched_result = {**result, 'actual': result['actual'][matched],
                              'validation': result['validation'].loc[matched],
                              'predictions': {k: v[matched] for k, v in result['predictions'].items()}}
            probes += summarize_probes(matched_result, name, context, cfg['bootstrap_replicates'],
                                       cfg['seed'], 'Age/sex matched validation')
        gains += paired_recoverability(result, name, context, cfg)
        if name == 'HeAR':
            effects, details = reliance(frame, embeddings[name], targets, result, cfg)
            if len(effects):
                write_table(effects, output / 'reliance.csv')
            save_json(output / 'reliance.json', details)
    write_table(pd.DataFrame(probes), output / 'probes.csv')
    write_table(fdr(pd.DataFrame(gains)), output / 'probe_increment.csv')
    metrics, comparison = diagnosis(frame, acoustic, embeddings, cfg)
    write_table(metrics, output / 'diagnosis.csv')
    write_table(comparison, output / 'diagnosis_increment.csv')
    summary = {
        'mode': 'development smoke' if smoke else 'full development',
        'manifest_sha256': fingerprint, 'extraction_signature': signature,
        'recordings': len(frame), 'participants': frame.participant_id.nunique(),
        'validation_initial_visits': int((frame.split.eq('val') & frame.initial_recording).sum()),
        'bootstrap_replicates': cfg['bootstrap_replicates'],
        'extractor_errors': {context: {key: int(table[key].sum())
                             for key in ['opensmile_errors', 'praat_errors']}
                             for context, table in acoustic.items()},
        'representations': {name: {**cfg['representations'][name], 'width': v.shape[1]}
                            for name, v in embeddings.items()},
        'test_labels_read': False,
    }
    save_json(output / 'DONE.json', summary)
    print(f'Completed paired coverage, probes and diagnostic comparisons on {len(frame)} recordings', flush=True)


def linear_cka(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    denominator = np.linalg.norm(a.T @ a, 'fro') * np.linalg.norm(b.T @ b, 'fro')
    return float(np.clip(np.linalg.norm(a.T @ b, 'fro') ** 2 / denominator, 0., 1.)) if denominator else np.nan


def compare_hear(frame, cfg, out, fingerprint, smoke):
    acoustic, embeddings, signature = read_pairs(frame, cfg, out, fingerprint)
    initial = frame.initial_recording.to_numpy()
    matched = frame.loc[initial].reset_index(drop=True)
    targets = acoustic['matched_2s'][TARGET_NAMES].to_numpy(dtype=float)[initial]
    candidates = {'Pretrained HeAR': embeddings['HeAR'][initial]}
    params = [{'checkpoint': 'Pretrained HeAR', 'selected_epoch': 0, 'encoder_parameters': None,
               'trainable_encoder_parameters': 0, 'embedding_width': 512}]
    for method, name in [('hear_lp_full', 'Full-tuned HeAR'), ('hear_lp_lora', 'LoRA HeAR')]:
        root = out / 'hear' / method
        receipt = json.loads((root / 'DONE.json').read_text())
        with np.load(root / 'vectors.npz', allow_pickle=False) as data:
            if (receipt['manifest_sha256'] != fingerprint or receipt['test_labels_read']
                    or receipt['smoke'] != smoke or not receipt['validation_prediction_check']
                    or receipt['signature'] != data['signature'].item()
                    or not np.array_equal(data['recording_ids'], matched.recording_id)):
                raise ValueError(f'Unmatched {name} embeddings')
            if data['embedding'].shape != (len(matched), 512) or not np.isfinite(data['embedding']).all():
                raise ValueError(f'Invalid {name} embeddings')
            candidates[name] = data['embedding']
        params.append({'checkpoint': name, 'selected_epoch': receipt['epoch'], 'embedding_width': 512,
                       **{k: receipt[k] for k in ['encoder_parameters', 'trainable_encoder_parameters']}})
    # The full-tuned adapter has the same parameter inventory as the pretrained backbone.
    params[0]['encoder_parameters'] = params[1]['encoder_parameters']
    rows = []
    pools = {'Initial training': matched.split.eq('train'), 'Initial validation': matched.split.eq('val')}
    for scope, mask in pools.items():
        for src, a in candidates.items():
            for dst, b in candidates.items():
                rows.append({'scope': scope, 'source': src, 'target': dst,
                             'participants': int(mask.sum()), 'linear_cka': linear_cka(a[mask], b[mask])})
    probes = []
    paired = []
    backbone_reference = None
    for name, matrix in candidates.items():
        print(f'Adapted representation probes: {name}', flush=True)
        result = probe(matrix, matched, targets, cfg['seed'])
        probes += summarize_probes(result, name, 'matched_2s', cfg['bootstrap_replicates'], cfg['seed'])
        decoded = result['predictions']['Embedding']
        if backbone_reference is None:
            backbone_reference = decoded
        else:
            common = {**result, 'predictions': {'Nuisance': backbone_reference,
                                               'Nuisance + embedding': decoded}}
            paired += paired_recoverability(common, name, 'matched_2s', cfg)
    dest = out / 'aggregate_hear'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'DONE.json').unlink(missing_ok=True)
    write_table(pd.DataFrame(rows), dest / 'cka.csv')
    write_table(pd.DataFrame(params), dest / 'parameters.csv')
    write_table(pd.DataFrame(probes), dest / 'checkpoint_probes.csv')
    write_table(fdr(pd.DataFrame(paired)), dest / 'checkpoint_increment.csv')
    save_json(dest / 'DONE.json', {'manifest_sha256': fingerprint, 'extraction_signature': signature,
              'participants': len(matched), 'smoke': smoke, 'test_labels_read': False})
