"""Participant-level prediction, residual models, and calibrated evaluation."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

from src.data.expansion_audit import feature_family
from src.training.acoustic_interpretability import (
    bootstrap_diagnostic_metrics, bootstrap_groups, diagnostic_head, nuisance_data, nuisance_fit, predictive_metrics,
)
from src.training.expansion_probes import add_reference_f0, embedding_designs, folds, predict_targets


def transform(a, b):
    replace = SimpleImputer(strategy='median', keep_empty_features=True).fit(a)
    x, v = replace.transform(a), replace.transform(b)
    scale = StandardScaler().fit(x)
    return scale.transform(x), scale.transform(v)


def linear_predict(x, q, y):
    if x.shape[1] == 0:
        return np.full(len(q), np.mean(y))
    model = diagnostic_head(x, y, np.ones(len(y)), .1)
    return model.predict_proba(q)[:, 1]


def probability(z, frame, pairs, seed, *, embeddings=False, nonlinear=False):
    prediction = np.full(len(frame), np.nan)
    for fit, evaluation in pairs:
        features = transform(z[fit], z[evaluation])
        if embeddings or features[0].shape[1] > 500:
            n_components = min(96, len(fit) - 1, features[0].shape[1])
            pca = PCA(n_components=n_components, svd_solver='randomized', random_state=seed).fit(features[0])
            features = transform(pca.transform(features[0]), pca.transform(features[1]))
        label = frame.label.iloc[fit]
        if nonlinear:
            model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                   l2_regularization=1., random_state=seed).fit(features[0], label)
            prediction[evaluation] = model.predict_proba(features[1])[:, 1]
        else:
            prediction[evaluation] = linear_predict(*features, label)
    return prediction


def nuisance_probability(frame, pairs):
    raw = nuisance_data(frame)
    p = np.full(len(frame), np.nan)
    for fit, valid in pairs:
        model = nuisance_fit(raw.iloc[fit])
        design = transform(model.transform(raw.iloc[fit]), model.transform(raw.iloc[valid]))
        p[valid] = linear_predict(*design, frame.label.iloc[fit])
    return p


def measured_arms(values, frame, pairs, seed):
    sets = {
        'Original same-span acoustics': [k for k in values if k.startswith(
            ('praat_full__', 'praat_stable__', 'egemaps__', 'spectral__'))],
        'Expanded conventional acoustics': [k for k in values if not k.startswith('compare__')],
        'eGeMAPS': [k for k in values if k.startswith('egemaps__')],
        'ComParE': [k for k in values if k.startswith('compare__')],
        'Expanded conventional + ComParE': list(values),
    }
    conventional = sets['Expanded conventional acoustics']
    for family in sorted(set(map(feature_family, conventional))):
        sets[family] = [name for name in conventional if feature_family(name) == family]
    for label, families in [('Pitch + perturbation + harmonicity',
                            {'Fundamental frequency', 'Jitter and shimmer', 'Voice quality and periodicity'}),
                           ('Spectral + cepstral + formants',
                            {'Spectral characteristics', 'MFCC', 'Dynamic MFCC', 'Cepstral prominence', 'Formants and resonance'}),
                           ('Temporal + stability',
                            {'Modulation and tremor', 'Nonlinear pitch and loudness dynamics', 'Phonation stability'})]:
        sets[label] = [name for name in conventional if feature_family(name) in families]
    scores = {}
    reference = 'f0_reference__sex_offset_semitones'
    for name, cols in sets.items():
        if not cols:
            continue
        if reference in cols:
            p = np.full(len(frame), np.nan)
            for a, b in pairs:
                design = add_reference_f0(values, frame, a)[cols].to_numpy(dtype=np.float32)
                p[b] = probability(design, frame, [(a, b)], seed)[b]
            scores[name] = p
        else:
            common = values[cols].to_numpy(dtype=np.float32)
            scores[name] = probability(common, frame, pairs, seed)
        if name in ['Original same-span acoustics', 'Expanded conventional acoustics', 'eGeMAPS', 'ComParE']:
            if reference in cols:
                p = np.full(len(frame), np.nan)
                for a, b in pairs:
                    design = add_reference_f0(values, frame, a)[cols].to_numpy(dtype=np.float32)
                    p[b] = probability(design, frame, [(a, b)], seed, nonlinear=True)[b]
                scores[name + ' (boosted)'] = p
            else:
                scores[name + ' (boosted)'] = probability(common, frame, pairs, seed, nonlinear=True)
    scores['Background metadata'] = nuisance_probability(frame, pairs)
    availability = np.isfinite(values.to_numpy(dtype=np.float32)).astype(np.float32)
    scores['Acoustic availability only'] = probability(availability, frame, pairs, seed)
    return scores


def residualize(z, audio, fold_pairs, *, frame=None, columns=None):
    prediction = np.full_like(z, np.nan)
    for fit, evaluate in fold_pairs:
        raw = audio
        if columns is not None:
            if 'f0_reference__sex_offset_semitones' in columns:
                raw = add_reference_f0(raw, frame, fit)
            raw = raw[columns].to_numpy(dtype=np.float32)
        a, b = transform(raw[fit], raw[evaluate])
        if a.shape[1] == 0:
            prediction[evaluate] = z[fit].mean(axis=0)
            continue
        center = z[fit].mean(axis=0)
        gram = a.T @ a + .1 * len(a) * np.eye(a.shape[1])
        theta = np.linalg.solve(gram, a.T @ (z[fit] - center))
        prediction[evaluate] = b @ theta + center
    return prediction


def representation_arms(z, acoustic, frame, pairs, seed):
    """Nested cross-fitting for reconstructed features and acoustic residuals."""
    label = frame.label.to_numpy()
    raw_nuisance = nuisance_data(frame)
    original = probability(z, frame, pairs, seed, embeddings=True)
    output = {'Original embedding': original}
    fields = [name for name in acoustic if not name.startswith('compare__')]
    conventional_ix = np.flatnonzero(~acoustic.columns.str.startswith('compare__'))
    compare_ix = np.flatnonzero(acoustic.columns.str.startswith('compare__'))
    sets = {'all conventional': fields, **{family: [k for k in fields if feature_family(k) == family]
                                          for family in sorted(set(map(feature_family, fields)))}}
    for fold_index, (fit, valid) in enumerate(pairs, start=1):
        print(f'Nested residual and reconstruction fit {fold_index}/{len(pairs)}', flush=True)
        inner = folds(frame, fit, valid, seed)
        latent_pca = PCA(n_components=min(96, len(fit)-1, z.shape[1]), svd_solver='randomized',
                        random_state=seed)
        scaler = StandardScaler().fit(z[fit])
        latent_pca.fit(scaler.transform(z[fit]))
        latent = latent_pca.transform(scaler.transform(z))
        measured = add_reference_f0(acoustic, frame, fit)
        for label_set, columns in sets.items():
            matrix = measured[columns].to_numpy(dtype=np.float32)
            predictable = residualize(latent, acoustic, inner, frame=frame, columns=columns)
            remainder = latent - predictable
            designs = {f'Residual embedding ({label_set})': remainder}
            if label_set != 'all conventional':
                designs[f'Original embedding + family ({label_set})'] = np.column_stack([latent, matrix])
            if label_set == 'all conventional':
                designs.update({'Acoustically predictable component': predictable,
                                'Residual + measured acoustics': np.column_stack([remainder, matrix]),
                                'Original embedding + measured acoustics': np.column_stack([latent, matrix])})
            for name, design in designs.items():
                output.setdefault(name, np.full(len(frame), np.nan))[valid] = linear_predict(
                    *transform(design[fit], design[valid]), label[fit])
            if label_set == 'all conventional':
                background = nuisance_fit(raw_nuisance.iloc[fit]).transform(raw_nuisance)
                for name, design in {
                    'Original embedding + metadata': np.column_stack([latent, background]),
                    'Original embedding + measured acoustics + metadata': np.column_stack([latent, matrix, background]),
                    'Residual embedding + metadata': np.column_stack([remainder, background]),
                }.items():
                    output.setdefault(name, np.full(len(frame), np.nan))[valid] = linear_predict(
                        *transform(design[fit], design[valid]), label[fit])
        designs = embedding_designs(z, frame, inner, seed)
        _, reconstructed = predict_targets(acoustic, frame, designs)
        reconstruction_arms = {
            'Reconstructed acoustics': reconstructed[:, conventional_ix],
            'Reconstructed ComParE': reconstructed[:, compare_ix],
            'Reconstructed acoustics + ComParE': reconstructed,
        }
        for name, design in reconstruction_arms.items():
            if design.shape[1]:
                output.setdefault(name, np.full(len(frame), np.nan))[valid] = probability(
                    design, frame, [(fit, valid)], seed)[valid]
    return output


def thresholds(y, p):
    fpr, tpr, threshold = roc_curve(y, p)
    score = (tpr + (1 - fpr)) / 2
    return float(threshold[np.argmax(score)])


def binary_rows(frame, predictions, fit, evaluation, seed, replicates, reference=None):
    y = frame.label.to_numpy()
    groups = frame.duplicate_component.to_numpy()
    accepted = frame.iloc[evaluation].matched.to_numpy()
    clean = frame.iloc[evaluation].quality_subset.to_numpy()
    results, paired, calibration = [], [], []
    fitted_thresholds = {k: thresholds(y[fit], p[fit]) for k, p in predictions.items()}
    for band, ix in [('All validation', evaluation), ('Age/sex matched', evaluation[accepted]),
                     ('Source voicing and clipping QC', evaluation[clean])]:
        actual = y[ix]
        if len(np.unique(actual)) < 2:
            continue
        w = bootstrap_groups(groups[ix], replicates, seed)
        pos = w[:, actual == 1].sum(axis=1)
        neg = w[:, actual == 0].sum(axis=1)
        good = (pos > 0) & (neg > 0)
        w, pos, neg = w[good], pos[good], neg[good]
        distributions = {}
        for model, p in predictions.items():
            tested = p[ix]
            score = predictive_metrics(actual, tested)
            cut = fitted_thresholds[model]
            pred = tested >= cut
            sens = pred[actual == 1].mean()
            spec = (~pred[actual == 0]).mean()
            boot = bootstrap_diagnostic_metrics(actual, tested, w)
            boot['sensitivity'] = w[:, actual == 1] @ pred[actual == 1] / pos
            boot['specificity'] = w[:, actual == 0] @ (~pred[actual == 0]) / neg
            boot['balanced_accuracy'] = (boot['sensitivity'] + boot['specificity']) / 2
            distributions[model] = boot
            row = {'stratum': band, 'arm': model, 'participants': len(ix), 'pd': int(actual.sum()),
                   'threshold_from_training_oof': cut, **score, 'sensitivity': sens, 'specificity': spec,
                   'balanced_accuracy': (sens + spec) / 2}
            for metric, samples in boot.items():
                row[metric + '_low'], row[metric + '_high'] = np.quantile(samples, [.025, .975]) if len(samples) else (np.nan, np.nan)
            results.append(row)
            edges = np.unique(np.r_[0., np.quantile(p[fit], np.arange(1, 10) / 10), 1.])
            cell = np.searchsorted(edges[1:-1], tested, side='right')
            for b in range(len(edges) - 1):
                keep = cell == b
                if keep.any():
                    calibration.append({'stratum': band, 'arm': model, 'bin': b, 'n': int(keep.sum()),
                                        'probability': float(tested[keep].mean()),
                                        'observed_fraction': float(actual[keep].mean())})
        if reference:
            base = next(row['auroc'] for row in results if row['stratum'] == band and row['arm'] == reference)
            for row in results:
                if row['stratum'] != band or row['arm'] == reference:
                    continue
                delta = distributions[row['arm']]['auroc'] - distributions[reference]['auroc']
                low, high = np.quantile(delta, [.025, .975]) if len(delta) else (np.nan, np.nan)
                paired.append({'arm': row['arm'], 'reference': reference, 'stratum': band,
                               'delta_auroc': row['auroc'] - base, 'low': low, 'high': high,
                               'above_chance_auroc_retention': (row['auroc'] - .5) / (base - .5)
                               if base > .5 else np.nan})
    return pd.DataFrame(results), pd.DataFrame(paired), pd.DataFrame(calibration)
