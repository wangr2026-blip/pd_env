import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.training.acoustic_interpretability import (
    linear_cka, overlap, participant_folds, ridge_predictions, shuffling_target,
)


def test_weighted_ridge_predictions_and_missing_targets():
    x = np.array([[0., 1.], [1., 0.], [2., 2.], [4., 3.], [7., 3.]])
    y = np.array([[0., np.nan, np.nan], [1., 2., np.nan], [2., 3., np.nan],
                  [4., 5., np.nan], [7., 6., np.nan]])
    people = np.array(['a', 'a', 'b', 'b', 'c'])
    alphas = np.array([.01, .1, 1.])
    result = ridge_predictions(x, y, people, x, alphas)
    assert result.shape == (3, 5, 3)
    assert np.isnan(result[:, :, 2]).all()
    for j in range(2):
        keep = np.isfinite(y[:, j])
        observed = people[keep]
        weights = np.array([1 / (observed == p).sum() for p in observed])
        for i, alpha in enumerate(alphas):
            reference = Ridge(alpha=alpha * weights.sum()).fit(x[keep], y[keep, j], sample_weight=weights)
            np.testing.assert_allclose(result[i, :, j], reference.predict(x))


def test_shuffle_preserves_target_masks_and_breaks_participant_pairing():
    y = np.array([[0., np.nan], [0., np.nan], [5., 5.], [5., 5.], [9., 9.]])
    ids = np.array(['a', 'a', 'b', 'b', 'c'])
    moved = shuffling_target(y, ids, 10)
    np.testing.assert_array_equal(np.isfinite(moved), np.isfinite(y))
    assert np.all(moved[np.isfinite(y)] != y[np.isfinite(y)])


def test_grouped_folds_and_matched_subsample():
    visits = [(f'p{i}', f'g{i // 2}', i % 2, first, 55 + i % 5)
              for i in range(24) for first in [True, False]]
    frame = pd.DataFrame(visits, columns=['participant_id', 'duplicate_component', 'label',
                                        'initial_recording', 'age'])
    for train, held in participant_folds(frame, 10):
        assert set(frame.iloc[train].duplicate_component).isdisjoint(frame.iloc[held].duplicate_component)
    initial = frame.loc[frame.initial_recording].assign(age_invalid=False, sex='Female')
    matched = initial.loc[overlap(initial, 10)]
    assert matched.label.value_counts().nunique() == 1


def test_linear_cka_is_scale_and_rotation_invariant():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 7))
    q = np.linalg.qr(rng.normal(size=(7, 7)))[0]
    np.testing.assert_allclose(linear_cka(x, 2 * x @ q + 5), 1.)


def test_diagnosis_uses_original_validation_visits_with_repeated_training():
    from src.training.acoustic_interpretability import diagnosis

    rng = np.random.default_rng(44)
    frame = pd.DataFrame([
        (f'p{i:02d}', f'g{i:02d}', i % 2, visit == 0, 'train' if i < 36 else 'val')
        for i in range(48) for visit in range(3)
    ], columns=['participant_id', 'duplicate_component', 'label', 'initial_recording', 'split'])
    frame = frame.assign(age=62., age_invalid=False, sex='Female',
                         phoneInfo='Synthetic phone', appVersion='Synthetic app', primary_sample_count=160000)
    values = pd.DataFrame({'praat__f0_mean_hz': rng.normal(size=len(frame))})
    values.iloc[::7] = np.nan
    models = {'Synthetic encoder': rng.normal(size=(len(frame), 5))}
    options = {'seed': 5, 'bootstrap_replicates': 4,
               'representations': {'Synthetic encoder': {'context': 'full'}}}
    metrics, deltas = diagnosis(frame, {'full': values, 'matched_2s': values}, models, options)
    assert metrics.loc[metrics.stratum.eq('All validation'), 'n'].eq(12).all()
    assert metrics.loc[metrics.stratum.eq('All validation'), 'pd_n'].eq(6).all()
    assert metrics.auroc.notna().all()
    assert deltas.metric.nunique() == 3


def test_grouped_bootstrap_metrics_match_sklearn_with_ties_and_zero_weights():
    from sklearn.metrics import average_precision_score, roc_auc_score
    from src.training.acoustic_interpretability import bootstrap_diagnostic_metrics

    y = np.array([0, 1, 1, 0, 0, 1])
    p = np.array([.1, .6, .1, .4, .6, .7])
    weights = np.array([[0, 2, 1, 3, 1, 1], [2, 0, 3, 1, 1, 0], [1, 2, 1, 0, 1, 0]])
    result = bootstrap_diagnostic_metrics(y, p, weights)
    np.testing.assert_allclose(result['auroc'], [roc_auc_score(y, p, sample_weight=w) for w in weights])
    np.testing.assert_allclose(result['average_precision'],
                               [average_precision_score(y, p, sample_weight=w) for w in weights])
    np.testing.assert_allclose(result['brier'], [np.average((y - p) ** 2, weights=w) for w in weights])
