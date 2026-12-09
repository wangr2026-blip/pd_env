"""Aggregate acoustics, layer probes, PD prediction, and model complementarity."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, r2_score

from mpower_common import save_json, write_table
from src.data.acoustic_probe import sha256
from scripts.run_acoustic_interpretability import store_vectors
from src.data.expansion_audit import design_table, feature_family
from src.models.expansion_embeddings import audit_source
from src.training.acoustic_interpretability import linear_cka, overlap, representation_fit, nuisance_data
from src.training.expansion_prediction import (
    binary_rows, linear_predict, measured_arms, probability, representation_arms, residualize, thresholds, transform
)
from src.training.expansion_probes import (
    add_reference_f0, folds, embedding_designs, predict_targets, reconstruction_scores, strongest_rank_association,
    study_probes, calibrated_probes
)


def initial_inputs(frame, out, fingerprint, seed):
    signature = audit_source(out, fingerprint)
    initial = frame.loc[frame.initial_recording].reset_index(drop=True)
    acoustic = pd.read_parquet(out / 'audit/first.parquet')
    if not acoustic.recording_id.equals(initial.recording_id):
        raise ValueError('Canonical acoustic analysis files do not match the manifest')
    availability = pd.read_csv(out / 'audit/feature_coverage.csv')
    names = availability.loc[availability.eligible_for_probes, 'feature'].tolist()
    initial = initial.assign(matched=False, quality_subset=initial.pitch_detected_s.ge(1)
                             & acoustic['quality__clipping_fraction'].le(.01))
    fit = np.flatnonzero(initial.split.eq('train'))
    evaluation = np.flatnonzero(initial.split.eq('val'))
    initial.loc[evaluation, 'matched'] = overlap(initial.iloc[evaluation], seed)
    values = design_table(acoustic)[names]
    if 'praat_full__f0_mean_hz' not in values:
        raise ValueError('The fixed F0 reference requires measured full-span F0')
    return initial, values.assign(f0_reference__sex_offset_semitones=np.nan), signature, fit, evaluation


def cached(root, name, frame, fingerprint, acoustic_signature):
    receipt = json.loads((root / f'{name}.json').read_text())
    if (receipt['manifest_sha256'] != fingerprint or receipt['test_labels_read']
            or receipt['acoustic_signature'] != acoustic_signature):
        raise ValueError('Representation and acoustic receipts disagree')
    with np.load(root / f'{name}.npz', allow_pickle=False) as archive:
        if (archive['signature'].item() != receipt['signature']
                or not np.array_equal(archive['recording_ids'], frame.recording_id)):
            raise ValueError('Representation order or cache signature changed')
        return {key: archive[key] for key in archive.files if key not in ['recording_ids', 'signature']}


def model_context(model):
    return 'full' if model == 'ast_audioset' else 'matched_2s'


def primary(model, representations):
    if model == 'ast_audioset':
        name = 'patches/mean_sd/window_mean'
    elif model == 'hear':
        name = 'mean'
    elif model == 'whisper_large_v3':
        name = 'block_16/mean_sd/window_mean'
    elif model == 'wavlm_large':
        name = 'block_12/mean_sd/window_mean'
    else:
        name = 'last_hidden/mean_sd/window_mean'
    return name, representations[name]


def confounder_scores(z, frame, fit, val, seed):
    x = representation_fit(z[fit], frame.iloc[fit], seed)
    a, b = transform(x.transform(z[fit]), x.transform(z[val]))
    raw = nuisance_data(frame)
    result = []
    for target in ['age', 'duration_s']:
        observed = raw[target].to_numpy()
        af, bv = np.isfinite(observed[fit]), np.isfinite(observed[val])
        if af.sum() >= 3 and bv.sum() >= 3:
            estimates = Ridge(alpha=.1 * af.sum()).fit(a[af], observed[fit][af]).predict(b[bv])
            result.append({'target': target, 'metric': 'R2', 'score': r2_score(observed[val][bv], estimates),
                           'n': int(bv.sum())})
    for target in ['sex', 'device', 'app']:
        groups = raw[target].to_numpy()
        support = pd.Series(groups[fit]).value_counts()
        labels = np.where(np.isin(groups, support.index[support >= 10]), groups, 'Other')
        keep_fit = labels[fit] != 'Missing'
        if len(np.unique(labels[fit][keep_fit])) < 2:
            continue
        classify = LogisticRegression(C=.1, max_iter=500).fit(a[keep_fit], labels[fit][keep_fit])
        masks = np.isin(labels[val], classify.classes_) & (labels[val] != 'Missing')
        if masks.sum() >= 3 and len(np.unique(labels[val][masks])) >= 2:
            result.append({'target': target, 'metric': 'balanced_accuracy',
                           'score': balanced_accuracy_score(labels[val][masks], classify.predict(b[masks])),
                           'n': int(masks.sum())})
    return pd.DataFrame(result)


def compact_scatter(names, observed, predicted):
    """Aggregate occupied bins for exact plots without exposing participant rows."""
    rows = []
    for target in names:
        a = observed[target].to_numpy()
        b = predicted[target].to_numpy()
        good = np.isfinite(a) & np.isfinite(b)
        if good.sum() < 3:
            continue
        low, high = np.quantile(np.r_[a[good], b[good]], [.01, .99])
        if low == high:
            continue
        edges = np.r_[-np.inf, np.linspace(low, high, 19), np.inf]
        counts, _, _ = np.histogram2d(a[good], b[good], bins=[edges, edges])
        for group_a, group_b in np.argwhere(counts >= 5):
            rows.append({'feature': target, 'observed_bin': int(group_a), 'predicted_bin': int(group_b),
                         'lower_plot_limit': low, 'upper_plot_limit': high,
                         'recordings': int(counts[group_a, group_b])})
    return pd.DataFrame(rows)


def analyze(base, cfg, full, fingerprint, out, model):
    frame, values, signature, fit, evaluation = initial_inputs(full, out, fingerprint, cfg['seed'])
    context = model_context(model)
    reps = cached(out / 'embeddings' / model, context, frame, fingerprint, signature)
    label, z = primary(model, reps)
    destination = out / 'analysis' / model
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'DONE.json').unlink(missing_ok=True)
    seed = cfg['seed']
    split = folds(frame, fit, evaluation, seed)
    main, reconstruction = study_probes(z, values, frame, fit, evaluation, seed)
    reference = add_reference_f0(values, frame, fit)
    mapper = representation_fit(z[fit], frame.iloc[fit], seed)
    associations = strongest_rank_association(z[evaluation], mapper.transform(z[evaluation]),
                                             reference.iloc[evaluation])
    write_table(main, destination / 'primary_probes.csv')
    write_table(associations, destination / 'rank_associations.csv')
    names = ['praat_full__f0_mean_hz', 'praat_full__jitter_local', 'praat_full__hnr_db',
             'f0_mod__relative_3_7', 'cepstral__cpps_db']
    names = [n for n in names if n in values]
    predicted = pd.DataFrame(reconstruction[evaluation], columns=values.columns)
    scatter = compact_scatter(names, reference.iloc[evaluation], predicted)
    write_table(scatter, destination / 'binned_recovery.csv')
    print(f'{model}: primary reconstruction and associations complete', flush=True)
    conventional = [name for name in values if not name.startswith('compare__')]
    keep = [values.columns.get_loc(n) for n in conventional]
    errors = reconstruction[evaluation][:, keep] - reference.iloc[evaluation][conventional].to_numpy()
    pd.DataFrame(errors, columns=conventional).to_parquet(destination / 'validation_errors_PRIVATE.parquet', index=False)
    arms = representation_arms(z, values, frame, split, seed)
    linear = mapper.transform(z)
    acoustic = reference[conventional].to_numpy(dtype=np.float32)
    # Fit the residual and acoustic decoder inside the outer training partition.
    inner = folds(frame, fit, evaluation, seed)
    residual = linear - residualize(linear, acoustic, inner)
    residual_design = embedding_designs(residual, frame, [(fit, evaluation)], seed)
    actual, pred = predict_targets(values[conventional], frame, residual_design)
    residual_probe = reconstruction_scores(actual[evaluation], pred[evaluation]).assign(feature=conventional)
    write_table(residual_probe, destination / 'residual_probes.csv')
    controls = [confounder_scores(sp, frame, fit, evaluation, seed).assign(representation=name)
                for name, sp in [('Original embedding', z), ('Residual embedding', residual)]]
    write_table(pd.concat(controls, ignore_index=True), destination / 'residual_confounders.csv')
    metrics, contrasts, calibration = binary_rows(frame, arms, fit, evaluation, seed,
                                                 cfg['bootstrap_replicates'], 'Original embedding')
    write_table(metrics, destination / 'diagnosis.csv')
    write_table(contrasts, destination / 'paired_diagnosis.csv')
    write_table(calibration, destination / 'calibration.csv')
    store_vectors(destination / 'predictions_PRIVATE.npz', frame.recording_id, arms, signature)
    print(f'{model}: nested reconstruction, residuals and classification complete', flush=True)
    save_json(destination / 'DONE.json', {'acoustic_signature': signature, 'manifest_sha256': fingerprint,
              'model': model, 'participants': len(frame), 'validation': len(evaluation),
              'primary_tap': label, 'context': context, 'analysis_sha256': sha256(__file__),
              'features': len(values.columns), 'test_labels_read': False})


def analyze_layers(cfg, full, fingerprint, out, model, *, previous_cache=False):
    frame, values, signature, fit, evaluation = initial_inputs(full, out, fingerprint, cfg['seed'])
    seed = cfg['seed']
    split = folds(frame, fit, evaluation, seed)
    layer_context = 'matched_2s' if model == 'hear' else 'full'
    if previous_cache:
        readouts = cached(out / 'embeddings' / model, layer_context, frame, fingerprint, signature)
        layers = {key.split('/')[0]: value for key, value in readouts.items()
                  if '/mean/' in key or key in {'mean', 'native_pooler/window_mean'}}
        destination = out / 'cached_layer_analysis' / model
    else:
        layers = cached(out / 'layers' / model, layer_context, frame, fingerprint, signature)
        destination = out / 'layer_analysis' / model
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'DONE.json').unlink(missing_ok=True)
    layer_accounts, layer_pd, layer_controls = [], {}, []
    for name, block in sorted(layers.items(), key=lambda p: (not p[0].startswith('block_'),
                                  int(p[0][6:]) if p[0].startswith('block_') else p[0])):
        result, _ = study_probes(block, values, frame, fit, evaluation, seed, methods=('ridge',))
        layer_accounts.append(result.assign(layer=name))
        layer_pd[name] = probability(block, frame, split, seed, embeddings=True)
        layer_controls.append(confounder_scores(block, frame, fit, evaluation, seed).assign(layer=name))
        print(f'{model}: {name} completed', flush=True)
    layers_result = pd.concat(layer_accounts, ignore_index=True)
    layers_result.to_csv(destination / 'layer_probes.csv.gz', index=False,
                         compression={'method': 'gzip', 'mtime': 0})
    grouped = layers_result.groupby(['layer', 'family', 'stratum'])[['r2', 'spearman']].median().reset_index()
    write_table(grouped, destination / 'layer_family.csv')
    layer_table, _, _ = binary_rows(frame, layer_pd, fit, evaluation, seed, cfg['bootstrap_replicates'])
    write_table(layer_table, destination / 'layer_diagnosis.csv')
    write_table(pd.concat(layer_controls, ignore_index=True), destination / 'layer_confounders.csv')
    save_json(destination / 'DONE.json', {'acoustic_signature': signature, 'manifest_sha256': fingerprint,
              'model': model, 'participants': len(frame), 'validation': len(evaluation),
              'context': layer_context, 'layers_examined': list(layers),
              'features': len(values.columns), 'test_labels_read': False})


def logs(p):
    clipped = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


def read_predictions(out, name, frame, signature):
    root = out / 'analysis' / name
    with np.load(root / 'predictions_PRIVATE.npz', allow_pickle=False) as d:
        if d['signature'].item() != signature or not np.array_equal(d['recording_ids'], frame.recording_id):
            raise ValueError('Prediction alignment disagrees with the audit')
        return d['Original embedding'].copy()


def concat_folds(zs, frame, split, seed):
    arrangements = []
    for tr, val in split:
        transformed = {}
        for name, z in zs.items():
            fitted = representation_fit(z[tr], frame.iloc[tr], seed)
            a, b = fitted.transform(z[tr])[:, :32], fitted.transform(z[val])[:, :32]
            transformed[name] = transform(a, b)
        arrangements.append((tr, val, transformed))
    return arrangements


def stacked_predictions(zs, frame, split, seed):
    """Generate base-model OOF logits anew inside each stacking fit partition."""
    recipes = []
    for fit, val in split:
        inside = folds(frame, fit, val, seed)
        one = {k: logs(probability(z, frame, inside, seed, embeddings=True)) for k, z in zs.items()}
        recipes.append((fit, val, one))
    return recipes


def compare(cfg, full, fingerprint, out):
    frame, values, signature, fit, evaluation = initial_inputs(full, out, fingerprint, cfg['seed'])
    seed = cfg['seed']
    split = folds(frame, fit, evaluation, seed)
    destination = out / 'comparisons'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'DONE.json').unlink(missing_ok=True)
    baseline = measured_arms(values, frame, split, seed)
    baseline_table, baseline_delta, baseline_calibration = binary_rows(
        frame, baseline, fit, evaluation, seed, cfg['bootstrap_replicates'], 'Original same-span acoustics')
    write_table(baseline_table, destination / 'acoustic_baselines.csv')
    write_table(baseline_delta, destination / 'acoustic_paired.csv')
    write_table(baseline_calibration, destination / 'acoustic_calibration.csv')
    z, predictions = {}, {}
    for model in cfg['models']:
        context = model_context(model)
        z[model] = primary(model, cached(out / 'embeddings' / model, context, frame, fingerprint, signature))[1]
        predictions[model] = read_predictions(out, model, frame, signature)
    print('Measured acoustic baselines complete', flush=True)
    y = frame.label.to_numpy()
    motifs = {name: representation_fit(v[fit], frame.iloc[fit], seed).transform(v[evaluation])
              for name, v in z.items()}
    distances = {name: pdist(value, metric='cosine') for name, value in motifs.items()}
    errors = {name: pd.read_parquet(out / 'analysis' / name / 'validation_errors_PRIVATE.parquet')
              for name in z}
    rows, acoustic_complementarity = [], []
    from itertools import combinations
    pair_names = list(combinations(z, 2))
    for a, b in pair_names:
        p, q = predictions[a], predictions[b]
        cut_a, cut_b = thresholds(y[fit], p[fit]), thresholds(y[fit], q[fit])
        subgroups = {'All validation': evaluation, 'Age/sex matched': evaluation[frame.iloc[evaluation].matched],
                     'Source voicing and clipping QC': evaluation[frame.iloc[evaluation].quality_subset]}
        acoustic_errors = errors[a].corrwith(errors[b], method='spearman')
        acoustic_summary = acoustic_errors.groupby([feature_family(k) for k in acoustic_errors.index])
        for family, group in acoustic_summary:
            acoustic_complementarity.append({'model_a': a, 'model_b': b, 'family': family,
                                              'median_error_spearman': group.median(),
                                              'features': int(group.notna().sum())})
        for outcome, test in subgroups.items():
            if len(np.unique(y[test])) != 2:
                continue
            pred_a, pred_b = p[test] >= cut_a, q[test] >= cut_b
            actual = y[test]
            rows.append({'model_a': a, 'model_b': b, 'stratum': outcome, 'n': len(test),
                         'oof_logit_spearman': spearmanr(logs(p[fit]), logs(q[fit])).statistic,
                         'oof_logit_pearson': np.corrcoef(logs(p[fit]), logs(q[fit]))[0, 1],
                         'validation_probability_spearman': spearmanr(p[test], q[test]).statistic,
                         'agreement': np.mean(pred_a == pred_b),
                         'both_false_positive': int(((actual == 0) & pred_a & pred_b).sum()),
                         'both_false_negative': int(((actual == 1) & ~pred_a & ~pred_b).sum()),
                         'only_one_wrong': int(((pred_a != actual) ^ (pred_b != actual)).sum()),
                         'auroc_a': roc_auc_score(actual, p[test]), 'auroc_b': roc_auc_score(actual, q[test]),
                         'acoustic_error_median_spearman_full': float(acoustic_errors.median()),
                         'linear_cka_full': linear_cka(motifs[a], motifs[b]),
                         'rsa_spearman_full': spearmanr(distances[a], distances[b]).statistic})
    write_table(pd.DataFrame(rows), destination / 'model_pairs.csv')
    write_table(pd.DataFrame(acoustic_complementarity), destination / 'pair_acoustics.csv')
    combined = concat_folds(z, frame, split, seed)
    stacks = stacked_predictions(z, frame, split, seed)
    all_models = [tuple(z)]
    output, differences = [], []
    for group in [*pair_names, *all_models]:
        reference = max(group, key=lambda name: roc_auc_score(y[fit], predictions[name][fit]))
        methods = {'Training-OOF selected single': predictions[reference],
                   'Mean probabilities': np.mean([predictions[name] for name in group], axis=0)}
        for method in ['Embedding concatenation', 'Logistic stack']:
            p = np.full(len(frame), np.nan)
            if method == 'Embedding concatenation':
                for a, b, blocks in combined:
                    x = np.column_stack([blocks[k][0] for k in group])
                    q = np.column_stack([blocks[k][1] for k in group])
                    p[b] = linear_predict(x, q, y[a])
            else:
                for a, b, one in stacks:
                    x = np.column_stack([one[k][a] for k in group])
                    q = np.column_stack([one[k][b] for k in group])
                    p[b] = linear_predict(*transform(x, q), y[a])
            methods[method] = p
        fit_table, delta, _ = binary_rows(frame, methods, fit, evaluation, seed, cfg['bootstrap_replicates'],
                                         'Training-OOF selected single')
        output.append(fit_table.assign(models=' + '.join(group), baseline_model=reference))
        differences.append(delta.assign(models=' + '.join(group), baseline_model=reference))
    write_table(pd.concat(output, ignore_index=True), destination / 'fusion.csv')
    write_table(pd.concat(differences, ignore_index=True), destination / 'fusion_paired.csv')
    save_json(destination / 'DONE.json', {'manifest_sha256': fingerprint, 'acoustic_signature': signature,
              'models': list(z), 'pairs': len(pair_names), 'analysis_sha256': sha256(__file__),
              'test_labels_read': False})


def tune_primary_probes(cfg, full, fingerprint, out, model):
    frame, values, signature, fit, evaluation = initial_inputs(full, out, fingerprint, cfg['seed'])
    context = model_context(model)
    key, vectors = primary(model, cached(out / 'embeddings' / model, context, frame, fingerprint, signature))
    dest = out / 'tuned_probes' / model
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'DONE.json').unlink(missing_ok=True)
    result = calibrated_probes(vectors, values, frame, fit, evaluation, cfg['seed'])
    write_table(result, dest / 'primary_probes.csv')
    save_json(dest / 'DONE.json', {'acoustic_signature': signature, 'manifest_sha256': fingerprint,
              'model': model, 'primary_tap': key, 'context': context,
              'features': len(values.columns), 'test_labels_read': False})
    print(f'{model}: matched-scale, grouped-CV nonlinear comparison complete', flush=True)
