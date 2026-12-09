import numpy as np
import pytest

from src.data.expanded_acoustics import contour_features, pitch_period_entropy, reference_snr_db


def test_reference_snr_separates_known_signal_and_noise():
    rng = np.random.default_rng(12)
    noise = rng.normal(0, .01, 16000)
    y = .1 * np.sin(2 * np.pi * 150 * np.arange(len(noise)) / 16000)
    expected = 10 * np.log10(np.mean(y ** 2) / np.mean(noise ** 2))
    assert reference_snr_db(y + noise, noise) == pytest.approx(expected, abs=.10)
    assert np.isnan(reference_snr_db(y, np.empty(0)))
    assert np.isnan(reference_snr_db(noise, noise))


def test_modulation_finds_planted_band_without_extrapolating_short_contours():
    t = np.arange(300) / 100
    in_band = contour_features(np.sin(2 * np.pi * 5 * t), 100, 'f0')
    adjacent = contour_features(np.sin(2 * np.pi * 9 * t), 100, 'f0')
    assert in_band['f0__relative_3_7'] > .98
    assert adjacent['f0__relative_3_7'] < .02
    assert np.isnan(contour_features(t[:100], 100, 'f0')['f0__power_3_7'])


def test_irregular_pitch_has_greater_residual_entropy():
    rng = np.random.default_rng(42)
    t = np.arange(220) / 100
    regular = np.sin(2 * np.pi * 4 * t)
    assert pitch_period_entropy(regular, 100) < pitch_period_entropy(regular + rng.normal(0, .3, len(t)), 100)


def test_reference_pitch_uses_only_the_fitting_controls_and_their_recorded_sex():
    import pandas as pd
    from src.training.expansion_probes import add_reference_f0

    vals = pd.DataFrame({'praat_full__f0_mean_hz': [100., 200., 400., 800., 300.]})
    meta = pd.DataFrame({'sex': ['Male', 'Female', 'Male', 'Female', 'Missing'],
                         'label': [0, 0, 0, 1, 0]})
    offset = add_reference_f0(vals, meta, [0, 1]).f0_reference__sex_offset_semitones
    np.testing.assert_allclose(offset[:4], [0, 0, 24, 24])
    assert np.isnan(offset.iloc[4])


def test_recovery_scores_are_scale_safe_and_rank_only_on_observed_rows():
    from src.training.expansion_probes import reconstruction_scores, strongest_rank_association
    import pandas as pd

    values = np.array([[1e-10], [2e-10], [4e-10], [np.nan], [6e-10]])
    guess = np.array([[1e-10], [2e-10], [4e-10], [1e6], [6e-10]])
    summary = reconstruction_scores(values, guess)
    assert summary.r2.iloc[0] == pytest.approx(1)
    assert summary.spearman.iloc[0] == pytest.approx(1)
    table = pd.DataFrame(values, columns=['praat_full__test'])
    rank = strongest_rank_association(guess, -guess, table)
    assert rank.embedding_axis_spearman.iloc[0] == pytest.approx(1)
    assert rank.pc_spearman.iloc[0] == pytest.approx(-1)


def test_tuned_probe_comparison_uses_the_same_held_out_targets():
    import pandas as pd
    from src.training.expansion_probes import calibrated_probes

    rng = np.random.default_rng(4)
    n = 48
    x = rng.normal(size=(n, 5))
    frame = pd.DataFrame({'participant_id': [f'p{i}' for i in range(n)],
                          'duplicate_component': [f'd{i}' for i in range(n)],
                          'initial_recording': True, 'label': np.arange(n) % 2,
                          'matched': np.arange(n) >= 42,
                          'sex': np.where(np.arange(n) % 3, 'Female', 'Male')})
    values = pd.DataFrame({'praat_full__f0_mean_hz': 150 + 20 * x[:, 0],
                           'quality__synthetic_target': x[:, 1] ** 2})
    result = calibrated_probes(x, values, frame, np.arange(36), np.arange(36, n), 8)
    assert set(result.method) == {'ridge', 'rbf'}
    assert result.loc[result.stratum.eq('All validation'), 'n'].eq(12).all()
    assert result.loc[result.stratum.eq('Age/sex matched'), 'n'].eq(6).all()
    assert result.alpha.notna().all()
