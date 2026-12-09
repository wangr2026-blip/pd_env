#!/usr/bin/env python3
"""Publish validated aggregate results and render the expansion notebook."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from build_acoustic_interpretability_notebooks import ROOT, code, markdown, write_notebook

OUT = ROOT / 'docs/results/acoustic_expansion'
MODEL_FILES = ('primary_probes', 'rank_associations', 'binned_recovery', 'diagnosis',
               'paired_diagnosis', 'calibration', 'residual_probes', 'residual_confounders')
LAYER_FILES = ('layer_family', 'layer_diagnosis', 'layer_confounders')
COMPARE_FILES = ('acoustic_baselines', 'acoustic_paired', 'acoustic_calibration',
                 'model_pairs', 'pair_acoustics', 'fusion', 'fusion_paired')
PRIVATE_COLUMNS = {'recording_id', 'participant_id', 'duplicate_component', 'audio_path', 'waveform_path'}


def export(source, smoke):
    audit = json.loads((source / 'audit/DONE.json').read_text())
    if audit['test_labels_read'] or (smoke != (audit['initial_train'] < 100)):
        raise ValueError('Expected matching development or smoke audit')
    dest = OUT / ('smoke' if smoke else 'development')
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ['feature_coverage.csv', 'feature_redundancy.csv', 'feature_heatmap.csv']:
        p = source.joinpath('audit', filename)
        if p.exists():
            data = pd.read_csv(p)
            if filename == 'feature_coverage.csv':
                for category in ['pd', 'control']:
                    n = 'train_' + category + '_observed'
                    if n in data:
                        small = data[n] < 5
                        for statistic in ['p10', 'p25', 'median', 'p75', 'p90']:
                            data.loc[small, 'train_' + category + '_' + statistic] = pd.NA
            data.to_csv(dest / filename, index=False)
    def guarded_table(path):
        d = pd.read_csv(path)
        if PRIVATE_COLUMNS & set(d.columns):
            raise ValueError(f'Participant data in {path.name}')
        if path.name in ['calibration.csv', 'acoustic_calibration.csv', 'binned_recovery.csv']:
            d = d.loc[d.n.ge(5)] if 'n' in d else d.loc[d.recordings.ge(5)]
        return d

    def collect(stage, names, prefix=''):
        locator = source / stage
        items = {key: [] for key in names}
        completed = {}
        for directory in sorted(locator.iterdir()) if locator.is_dir() else []:
            receipt = directory / 'DONE.json'
            if not receipt.is_file():
                continue
            proof = json.loads(receipt.read_text())
            if (proof['test_labels_read'] or proof['manifest_sha256'] != audit['manifest_sha256']
                    or proof['acoustic_signature'] != audit['extraction_signature']):
                raise ValueError('Cannot publish mismatched cohorts or cache revisions')
            for key in names:
                items[key].append(guarded_table(directory / (key + '.csv')).assign(model=directory.name))
            completed[directory.name] = proof
        for name, rows in items.items():
            if rows:
                if name in ['primary_probes', 'rank_associations']:
                    pd.concat(rows, ignore_index=True).to_csv(
                        dest / (prefix + name + '.csv.gz'), index=False, compression={'method': 'gzip', 'mtime': 0})
                else:
                    pd.concat(rows, ignore_index=True).to_csv(dest / (prefix + name + '.csv'), index=False)
        return completed

    models = collect('analysis', MODEL_FILES)
    layers = collect('layer_analysis', LAYER_FILES)
    cached_layers = collect('cached_layer_analysis', LAYER_FILES, prefix='cached_')
    tuned = collect('tuned_probes', ['primary_probes'], prefix='tuned_')
    comparison = source / 'comparisons/DONE.json'
    if comparison.is_file():
        proof = json.loads(comparison.read_text())
        if (proof['test_labels_read'] or proof['manifest_sha256'] != audit['manifest_sha256']
                or proof['acoustic_signature'] != audit['extraction_signature']):
            raise ValueError('Comparison receipt does not match the acoustic audit')
        for name in COMPARE_FILES:
            guarded_table(source / 'comparisons' / (name + '.csv')).to_csv(dest / (name + '.csv'), index=False)
    reliability = source / 'repeatability/DONE.json'
    repeatability = None
    if reliability.is_file():
        proof = json.loads(reliability.read_text())
        if proof['test_labels_read'] or proof['manifest_sha256'] != audit['manifest_sha256']:
            raise ValueError('Split-half sample did not use the audited development manifest')
        repeatability = proof['training_people']
        raw = guarded_table(reliability.with_name('split_half.csv'))
        raw.loc[raw.n.lt(5), ['mae', 'spearman', 'mae_relative_to_iqr']] = pd.NA
        raw.to_csv(dest / 'split_half.csv', index=False)
    (dest / 'STATUS.json').write_text(json.dumps({'audit': audit, 'model_probes': models, 'layer_probes': layers, 'cached_layer_probes': cached_layers,
                                                  'repeatability_training_people': repeatability,
                                                  'matched_scale_tuned_probes': tuned,
                                                  'cross_model_comparisons': comparison.is_file(),
                                                  'smoke': smoke}, indent=2) + '\n')


def cells(folder):
    return [
        markdown("""
            # Acoustic information and residual prediction in mPower

            This report asks which conventional acoustic properties are recoverable
            from pretrained audio encoders, how those properties relate to PD
            prediction, and whether multiple encoders offer complementary signals.
            Data are from the original mPower development split, with participant-reported
            diagnosis. The final test remains sealed. The saved status table distinguishes
            executed sections from pending work and identifies the sample analyzed.

            Train and validation participants remain separate. Evaluation uses each
            person's original first assessment. A smoke export checks execution on a
            small stratified sample and serves as implementation evidence.

            Prior mPower analyses show why this matters. Repeated recordings can
            share participant-specific patterns across splits. Background noise,
            reverberation and clipping can alter discrimination in remote phonation.
            [Participant leakage in mPower](https://arxiv.org/abs/1706.09574) ·
            [Recording-quality study](https://doi.org/10.1016/j.specom.2020.12.007)
        """),
        code(f"folder = '{folder}'"),
        code("""
            from pathlib import Path
            import json

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            from IPython import get_ipython
            from IPython.display import display

            if get_ipython() is not None:
                get_ipython().run_line_magic('matplotlib', 'inline')
            root = Path.cwd()
            if not (root / 'docs/results').is_dir():
                root = root.parent
            results = root / 'docs/results/acoustic_expansion' / folder
            status = json.loads((results / 'STATUS.json').read_text())
            plt.rcParams.update({'figure.dpi': 96, 'axes.spines.top': False,
                                 'axes.spines.right': False, 'font.size': 9})

            def table(name):
                for extension in ['.csv', '.csv.gz']:
                    p = results / (name + extension)
                    if p.is_file():
                        return pd.read_csv(p)
                return pd.DataFrame()

            def matrix(data, title, colorbar, bounds=None):
                if data.empty:
                    return
                fig, ax = plt.subplots(figsize=(max(6, len(data.columns) * .65),
                                                min(20, max(3, len(data.index) * .35))))
                lo, hi = bounds or (None, None)
                p = ax.imshow(data, aspect='auto', cmap='RdBu_r', vmin=lo, vmax=hi)
                ax.set(xticks=np.arange(len(data.columns)), yticks=np.arange(len(data.index)),
                       yticklabels=data.index, title=title)
                ax.set_xticklabels(data.columns, rotation=55, ha='right')
                fig.colorbar(p, ax=ax, label=colorbar)
                fig.tight_layout()
                plt.show()

            display(pd.DataFrame([status['audit']]).T.rename(columns={0: 'verified audit'}))
            display(pd.DataFrame([{'scope': 'Smoke' if status['smoke'] else 'Development',
                                   'model probes complete': len(status['model_probes']),
                                   'dense layer probes complete': len(status['layer_probes']),
                                   'cached layer probes complete': len(status['cached_layer_probes']),
                                   'model-pair comparisons complete': status['cross_model_comparisons']}]))
        """),
        markdown("""
            ## 1. Acoustic measurements, coverage, and redundancy

            **Question.** Which acoustic measurements are usable on sustained vowels,
            and where are feature definitions or missingness likely to affect comparisons?

            **Method.** Compute the original Praat and spectral summaries, recover the
            verified same-span eGeMAPS functionals, and add dynamic MFCCs, pitch and
            loudness modulation, CPPS, PPE, wavelet and Teager summaries, GNE,
            band-noise proxies, and ComParE. Exact definitions, equations, numerical
            support rules, and vendor references are in `docs/ACOUSTIC_EXPANSION.md`.
            Estimate environmental SNR only when there is a plausible reference
            noise segment. Frame dynamic range is reported as its own quantity.

            **Controls.** Coverage and data variability are assessed on the training
            split. Audit correlations use centered mean ranks for missing entries,
            making their agreement sensitive to feature coverage. The example
            heatmap shows a fixed list of representative features, while the
            feature table reports the nearest absolute rank correlate for every
            usable target. Distribution figures show aggregated training
            quantiles. Missing measurements have their own denominators.
        """),
        code("""
            coverage = table('feature_coverage')
            redundant = table('feature_redundancy')
            heat = table('feature_heatmap')
            if not coverage.empty:
                coverage['coverage'] = coverage.available_recordings / status['audit']['recordings']
                display(coverage.groupby('family').agg(features=('feature', 'size'),
                    usable=('eligible_for_probes', 'sum'), median_coverage=('coverage', 'median'),
                    minimum_coverage=('coverage', 'min')).round(3))
                display(coverage.sort_values('coverage').head(18).round(3))
                report = coverage.groupby('family').coverage.agg(['min', 'median']).sort_values('median')
                ax = report.plot.barh(figsize=(8, 5), color=['#91A9BA', '#275777'],
                                      title='Acoustic coverage by feature family', xlim=(0, 1.02))
                ax.set_xlabel('Fraction of analyzed recordings with a finite measurement')
                plt.tight_layout()
                plt.show()
                examples = ['praat_full__f0_mean_hz', 'praat_full__hnr_db', 'cepstral__cpps_db',
                            'f0_mod__relative_3_7', 'f0_mod__ppe_bits', 'quality__voiced_fraction']
                plot = coverage.set_index('feature').reindex(examples)
                fig, axes = plt.subplots(2, 3, figsize=(10, 5))
                units = ['Hz', 'dB', 'dB', 'fraction', 'bits', 'fraction']
                for ax, (name, line), unit in zip(axes.ravel(), plot.iterrows(), units):
                    for i, (group, color) in enumerate([('control', '#2E6489'), ('pd', '#AA5A42')]):
                        a, m, b = [line.get(f'train_{group}_{k}', np.nan) for k in ['p10', 'median', 'p90']]
                        if np.isfinite(m):
                            ax.hlines(i, a, b, color=color)
                            ax.plot(m, i, 'o', color=color)
                    ax.set(yticks=[0, 1], yticklabels=['Control', 'PD'],
                           title=name.replace('__', ' · '), xlabel=f'{unit} (10th to 90th percentile)')
                fig.tight_layout()
                plt.show()
            if not redundant.empty:
                display(redundant.sort_values('partners_at_abs_rho_0p95', ascending=False).head(15))
            if not heat.empty:
                from scipy.cluster.hierarchy import leaves_list, linkage
                from scipy.spatial.distance import squareform

                association = heat.set_index('feature')
                association = association.reindex(columns=association.index)
                distance = 1 - np.clip(association.fillna(0).abs().to_numpy(), 0, 1)
                distance = (distance + distance.T) / 2
                np.fill_diagonal(distance, 0)
                order = leaves_list(linkage(squareform(distance), method='average'))
                matrix(association.iloc[order, order], 'Training acoustic rank redundancy', 'Rank correlation', (-1, 1))
            repeatability = table('split_half')
            if not repeatability.empty:
                repeats = repeatability.groupby('family').agg(
                    median_spearman=('spearman', 'median'), median_relative_mae=('mae_relative_to_iqr', 'median'),
                    assessed=('spearman', 'count')).sort_values('median_spearman')
                display(repeats.round(3))
                ax = repeats.median_spearman.plot.barh(figsize=(8, 5), color='#356C7C',
                                                       title='Within-recording split-half stability')
                ax.set_xlabel('Median feature Spearman correlation between halves')
                plt.tight_layout()
                plt.show()
        """),
        markdown("""
            **Interpretation.** Coverage is separate from estimator validity. A finite
            value can still reflect recording gain, pitch tracking or the duration of
            the chosen span. Extremely similar columns seldom represent independent
            voice properties. The original inverse HNR and the Praat jitter/shimmer
            derivative identities are known examples. The heatmap orders the
            representatives by average-linkage clustering on `1 − |ρ|`.
            Split-half stability compares two portions of a single vowel on a balanced
            training-only sample. Drift and changing breath support can contribute
            to differences. The resulting scores describe within-recording stability.
        """),
        markdown("""
            ## 2. Rank association and linear versus nonlinear recovery

            **Question.** Which acoustic targets can be read from each representation?

            **Method.** Spearman's rho is the correlation of two rank orderings. A
            model can rank recordings accurately even when its predictions miss the
            absolute measurement scale. For each target, the association table saves
            the strongest absolute correlation among raw embedding coordinates and
            among principal components fitted on training recordings. This maximum
            is exploratory and sensitive to the number of coordinates examined.

            The linear probe predicts a descriptor with a weighted sum of standardized
            embedding components and an intercept. Ridge penalizes the sum of squared
            weights. The nonlinear comparator uses random Fourier features to
            approximate a radial-basis kernel before the same ridge readout. Each is
            fitted only on development training participants. R² is
            `1 − squared prediction error / squared error of the validation mean`.
            MAE measures absolute error in the descriptor's own units. These are
            measures of recoverability. PD classification is evaluated separately.

            For example, R² = 0.90 means a probe's total squared error was 10% of
            the error of assigning every validation recording the same feature
            value, namely that feature's validation mean. That mean defines the
            scoring denominator. The fitted probe never sees it. Negative R²
            means errors exceeded this denominator. Spearman's rho still tells
            us whether high and low measured values tended to be ordered correctly.

            The fixed-penalty sweep uses differently scaled linear and random Fourier
            inputs. Its nonlinear scores are a diagnostic for this exact configuration.
            The matched-scale comparison standardizes both readouts within fitting
            partitions and selects ridge penalties in grouped training folds.
        """),
        code("""
            probes = table('primary_probes')
            tuned = table('tuned_primary_probes')
            ranks = table('rank_associations')
            if not probes.empty:
                focus = probes.loc[probes.stratum.eq('All validation')]
                summary = focus.groupby(['model', 'method', 'family'])[['r2', 'spearman']].median().reset_index()
                display(summary.round(3))
                panel = summary.loc[summary.method.eq('ridge')].pivot(index='family', columns='model', values='r2')
                matrix(panel, 'Linear acoustic reconstruction by family', 'Median held-out R²', (-.5, 1))
                order = focus.loc[focus.method.eq('ridge') & ~focus.feature.str.startswith('compare__')]
                grid = order.pivot(index='feature', columns='model', values='r2')
                # Choose one fixed representative for each family for a legible figure.
                examples = order[['family', 'feature']].drop_duplicates().sort_values('feature')
                examples = examples.groupby('family', sort=True).first().feature
                matrix(grid.reindex(examples), 'One illustrative target per family', 'Held-out R²', (-.5, 1))
                wide = focus.groupby(['model', 'method']).r2.median().unstack()
                display(wide.round(3).rename_axis(columns='Median target R²'))
                if {'ridge', 'rbf'}.issubset(wide):
                    ax = wide[['ridge', 'rbf']].plot.bar(figsize=(9, 4), title='Linear and nonlinear probe performance')
                    ax.set_ylabel('Median feature R² on validation')
                    plt.tight_layout()
                    plt.show()
            if not tuned.empty:
                tuned_main = tuned.loc[tuned.stratum.eq('All validation')]
                tuned_comparison = tuned_main.groupby(['model', 'method']).r2.median().unstack()
                display(tuned_comparison.round(3))
                ax = tuned_comparison[['ridge', 'rbf']].plot.bar(figsize=(9, 4),
                    title='Linear and nonlinear recovery after matched-scale tuning')
                ax.set_ylabel('Median target R² on validation')
                plt.tight_layout()
                plt.show()
            else:
                print('The matched-scale, training-tuned probe comparison has no verified results in this export.')
            if not ranks.empty:
                for measure, title in [('embedding_axis_spearman', 'Embedding coordinates'),
                                       ('pc_spearman', 'Training-fitted principal components')]:
                    g = ranks.assign(absolute=ranks[measure].abs()).pivot_table(index='family', columns='model', values='absolute')
                    matrix(g, title + ' and acoustic ranks', 'Mean target-wise maximum |ρ|', (0, 1))
            scatter = table('binned_recovery')
            if not scatter.empty:
                name = 'whisper_large_v3' if 'whisper_large_v3' in set(scatter.model) else scatter.model.iloc[0]
                subset = scatter.loc[scatter.model.eq(name)]
                examples = subset.feature.unique()[:4]
                fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 3.7), squeeze=False)
                for ax, feature in zip(axes.ravel(), examples):
                    t = subset.loc[subset.feature.eq(feature)]
                    lo, hi = t.lower_plot_limit.iloc[0], t.upper_plot_limit.iloc[0]
                    mid = lambda ix: lo + (ix - .5) * (hi - lo) / 18
                    ax.scatter(mid(t.observed_bin), mid(t.predicted_bin), s=np.sqrt(t.recordings) * 4, color='#27708E')
                    ax.plot([lo, hi], [lo, hi], '--', color='0.5')
                    ax.set(xlabel='Measured (feature units)', ylabel='Recovered (feature units)',
                           title=feature.replace('__', ' · '))
                fig.suptitle(name + ' · grouped validation bins')
                fig.tight_layout()
                plt.show()
        """),
        markdown("""
            **Interpretation.** High recovery establishes that a readout can recover
            the measurement on the same audio. It can arise from shared spectral
            information, pooled timing, or recurring participant and recording
            characteristics. The full feature tables also retain low, negative and
            undefined scores. The binned plot omits sparse cells and represents
            counts rather than participant points.
        """),
        markdown("""
            ## 3. Layers and confounders

            **Question.** Do layers that recover more acoustics also predict PD more
            accurately, and do they contain age, duration, sex or recording metadata?

            **Method.** Mean-pool the hidden sequence within each encoder's audio
            context. Fit the same regularized probe and diagnostic head across blocks.
            Age and duration scores are held-out regression R². Device, app version
            and recorded sex scores use balanced class accuracy, with rare fitting
            categories pooled. HeAR uses its native two-second windows. Other layer
            runs use the first up to ten seconds as a single input.
        """),
        code("""
            layers = table('layer_family')
            layer_pd = table('layer_diagnosis')
            confounders = table('layer_confounders')
            cached_taps = table('cached_layer_diagnosis')
            if not cached_taps.empty:
                display(cached_taps.loc[cached_taps.stratum.eq('All validation'),
                    ['model', 'arm', 'participants', 'auroc', 'average_precision']].round(3))
            def layer_number(x):
                return pd.to_numeric(x.str.extract(r'([0-9]+)', expand=False))
            if not layers.empty:
                primary = layers.loc[layers.stratum.eq('All validation')].copy()
                primary['block'] = layer_number(primary.layer)
                tracks = primary.groupby(['model', 'block'])[['r2', 'spearman']].median().reset_index()
                for metric, label in [('r2', 'Acoustic R²'), ('spearman', 'Acoustic Spearman')]:
                    ax = tracks.pivot(index='block', columns='model', values=metric).plot(figsize=(9, 4))
                    ax.set(xlabel='Transformer block', ylabel=label, title='Median across acoustic families')
                    plt.tight_layout()
                    plt.show()
                spotlight = ['ast_audioset', 'whisper_large_v3']
                for model, rows in primary.loc[primary.model.isin(spotlight)].groupby('model'):
                    panel = rows.pivot(index='family', columns='block', values='r2')
                    matrix(panel, model + ' acoustic recovery by block and family', 'Median held-out R²', (-.2, 1))
            if not layer_pd.empty:
                p = layer_pd.loc[layer_pd.stratum.eq('All validation')].copy()
                p['block'] = layer_number(p.arm)
                ax = p.pivot(index='block', columns='model', values='auroc').plot(figsize=(9, 4))
                ax.set(xlabel='Transformer block', ylabel='PD validation AUROC', title='PD prediction by encoder block')
                plt.tight_layout()
                plt.show()
            if not confounders.empty:
                confounders['block'] = layer_number(confounders.layer)
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                for ax, target in zip(axes, ['age', 'device']):
                    v = confounders.loc[confounders.target.eq(target)]
                    if len(v):
                        v.pivot(index='block', columns='model', values='score').plot(ax=ax)
                    ax.set(xlabel='Transformer block', title=target.title(),
                           ylabel='Validation R²' if target == 'age' else 'Balanced accuracy')
                fig.tight_layout()
                plt.show()
        """),
        markdown("""
            ## 4. PD signal in measured, reconstructed and residual representations

            **Question.** How much do measured acoustics and frozen embeddings each
            contribute to separating reported PD from controls?

            **Methods and controls.** Compare conventional, eGeMAPS and ComParE
            baselines to frozen embeddings, reconstructed acoustics and combinations.
            Generate reconstructed training features in nested participant folds.
            Residualization fits the part of the embedding linearly predictable from
            measured acoustics and subtracts it. Report both the predictable component
            and the remainder, including family-specific removals. The ratio
            `(residual AUROC − 0.5) / (original AUROC − 0.5)` describes retention on an
            above-chance AUROC scale when the original value exceeds 0.5. Linear
            residualization removes modelled dependence and remaining predictive
            value can reflect unmeasured acoustic or background factors.

            The age/sex and voicing/clipping sensitivity panels score the same fitted
            predictors on different subsets. Matching uses ages 50–80 and equal
            PD/control counts within five-year age bands and recorded-sex strata.
            Quality screening requires at least one second of tracked pitch and at
            most 1% clipping. Sensitivity and specificity use thresholds
            set on training out-of-fold predictions. Error bars use paired resampling
            of duplicate-linked participant components. Calibration compares predicted
            probabilities with the observed fraction of reported PD in occupied bins.
        """),
        code("""
            diagnosis = table('diagnosis')
            acoustic = table('acoustic_baselines')
            paired = table('paired_diagnosis')
            if not acoustic.empty:
                display(acoustic.loc[acoustic.stratum.eq('All validation')].sort_values('auroc', ascending=False)
                        [['arm', 'participants', 'auroc', 'average_precision', 'balanced_accuracy',
                          'sensitivity', 'specificity', 'brier']].round(3))
                measure_arms = ['Original same-span acoustics', 'Expanded conventional acoustics',
                    'Expanded conventional acoustics (boosted)', 'eGeMAPS', 'ComParE', 'Background metadata']
                panel = acoustic.loc[acoustic.arm.isin(measure_arms)].pivot(
                    index='arm', columns='stratum', values='auroc').reindex(measure_arms)
                matrix(panel, 'Measured acoustic and metadata sensitivity', 'Validation AUROC', (.45, 1))
            if not diagnosis.empty:
                main = diagnosis.loc[diagnosis.stratum.eq('All validation')]
                arms = ['Original embedding', 'Reconstructed acoustics', 'Reconstructed acoustics + ComParE',
                        'Acoustically predictable component', 'Residual embedding (all conventional)',
                        'Residual + measured acoustics']
                draw = main.loc[main.arm.isin(arms)].pivot(index='model', columns='arm', values='auroc')
                matrix(draw, 'Predictive information after acoustic decomposition', 'Validation AUROC', (.5, 1))
                display(diagnosis.loc[diagnosis.arm.isin(arms),
                        ['model', 'stratum', 'arm', 'participants', 'auroc', 'average_precision',
                         'balanced_accuracy', 'sensitivity', 'specificity', 'brier']].round(3))
                view = diagnosis.loc[diagnosis.arm.eq('Original embedding')]
                fig, ax = plt.subplots(figsize=(8, 4.5))
                models = sorted(view.model.unique())
                for i, (stratum, rows) in enumerate(view.groupby('stratum')):
                    v = rows.set_index('model').reindex(models)
                    y = np.arange(len(models)) + (i - 1) * .20
                    interval = np.maximum(0, [v.auroc - v.auroc_low, v.auroc_high - v.auroc])
                    ax.errorbar(v.auroc, y, xerr=interval,
                                fmt='o', ms=4, capsize=2, label=stratum)
                ax.axvline(.5, color='.5', linestyle='--')
                ax.set(yticks=np.arange(len(models)), yticklabels=models,
                       xlabel='AUROC and participant-component 95% interval',
                       title='Diagnostic discrimination across sensitivity cohorts')
                ax.legend(fontsize=8)
                fig.tight_layout()
                plt.show()
            if not paired.empty:
                sel = paired.loc[paired.arm.eq('Residual embedding (all conventional)')].copy()
                if len(sel):
                    fig, ax = plt.subplots(figsize=(8, max(3, .3 * len(sel))))
                    y = np.arange(len(sel))
                    ax.hlines(y, sel.low, sel.high, color='#597A8C')
                    ax.scatter(sel.delta_auroc, y, color='#244F66')
                    ax.axvline(0, color='.5', linestyle='--')
                    ax.set(yticks=y, yticklabels=sel.model + ' · ' + sel.stratum,
                           xlabel='Paired AUROC change', title='Effect of removing acoustically predicted information')
                    fig.tight_layout()
                    plt.show()
            calibration = table('calibration')
            if not calibration.empty:
                fig, ax = plt.subplots(figsize=(6, 4))
                subset = calibration.loc[calibration.arm.eq('Original embedding') & calibration.stratum.eq('All validation')]
                for model, rows in subset.groupby('model'):
                    ax.plot(rows.probability, rows.observed_fraction, '-o', ms=3, label=model)
                ax.plot([0, 1], [0, 1], '--', color='0.5')
                ax.set(xlabel='Mean predicted probability', ylabel='Observed PD fraction',
                       title='Calibration on the original validation visits')
                ax.legend(fontsize=7, ncols=2)
                fig.tight_layout()
                plt.show()
        """),
        markdown("""
            ### What remains accessible after acoustic subtraction?

            The residual probe refits the embedding-to-acoustic readout after
            subtraction. Compare its recovery on the same original validation
            targets. The age probe uses continuous recorded age as its target.
            A drop in age R² shows that the removed embedding directions carried
            age information. It cannot tell us how much the PD classifier relied
            on age or how much age information other readouts could still recover.
        """),
        code("""
            residual_recovery = table('residual_probes')
            residual_controls = table('residual_confounders')
            if not residual_recovery.empty and not probes.empty:
                original_recovery = probes.loc[probes.stratum.eq('All validation') & probes.method.eq('ridge')]
                check = residual_recovery.merge(original_recovery[['model', 'feature', 'family', 'r2', 'spearman']],
                    on=['model', 'feature'], suffixes=('_residual', '_original'))
                grouped = check.groupby(['model', 'family'])[['r2_original', 'r2_residual',
                    'spearman_original', 'spearman_residual']].median().reset_index()
                grouped['r2_change'] = grouped.r2_residual - grouped.r2_original
                matrix(grouped.pivot(index='family', columns='model', values='r2_change'),
                       'Change in linear feature recovery after subtraction', 'Change in family median R²', (-1, 1))
                display(grouped.groupby('family')[['r2_original', 'r2_residual',
                    'spearman_original', 'spearman_residual']].median().round(3))
            if not residual_controls.empty:
                age = residual_controls.loc[residual_controls.target.eq('age')].pivot(
                    index='model', columns='representation', values='score')
                ax = age.plot.bar(figsize=(8, 4), title='Age prediction before and after acoustic subtraction')
                ax.set_ylabel('Validation R² for recorded age')
                plt.tight_layout()
                plt.show()
                display(residual_controls.groupby(['target', 'metric', 'representation']).score.median()
                        .unstack().round(3))
        """),
        markdown("""
            ## 5. Model agreement, geometry and fusion

            **Question.** Do different encoders make the same mistakes, and does their
            combination improve prediction?

            **Method.** Compare rank and linear correlations of training out-of-fold
            logits, predicted probability agreement, and overlapping false positives
            and false negatives. Linear CKA compares centered second-order geometry
            in training-fitted embedding PCs. For centered validation matrices X and Y,
            it divides `||XᵀY||²_F` by `||XᵀX||_F × ||YᵀY||_F`, with `||·||_F`
            the square root of the sum of squared entries. High CKA means the encoders
            organize recordings in similar linear geometry. RSA asks whether the same
            pairs of recordings are close together. It computes cosine dissimilarities
            in each model and correlates the ranks of the corresponding pairs.
            Shared errors use training-derived decision thresholds. Compare averaging,
            training-fold embedding concatenation and nested out-of-fold logistic
            stacking against the best single model as selected by training OOF AUROC.
            These paired gains test predictive complementarity. Pair similarity and
            overlap alone can reflect shared participant traits and acquisition conditions.
        """),
        code("""
            pairs = table('model_pairs')
            fusion = table('fusion_paired')
            if not pairs.empty:
                v = pairs.loc[pairs.stratum.eq('All validation')]
                for measurement, label in [('linear_cka_full', 'Linear CKA'),
                                           ('rsa_spearman_full', 'RSA rank correlation'),
                                           ('oof_logit_spearman', 'Training OOF logit rank correlation'),
                                           ('agreement', 'Validation classification agreement'),
                                           ('acoustic_error_median_spearman_full', 'Acoustic reconstruction error agreement'),
                                           ('both_false_negative', 'Shared false negatives'),
                                           ('both_false_positive', 'Shared false positives')]:
                    g = v.pivot(index='model_a', columns='model_b', values=measurement)
                    matrix(g.combine_first(g.T), label, measurement.replace('_', ' '))
            acoustic_pairs = table('pair_acoustics')
            if not acoustic_pairs.empty:
                display(acoustic_pairs.groupby('family').median_error_spearman.agg(['min', 'median', 'max']).round(3))
            if not fusion.empty:
                selection = fusion.loc[fusion.stratum.eq('All validation')].sort_values('delta_auroc', ascending=False).head(16)
                display(selection.round(3))
                fig, ax = plt.subplots(figsize=(8, max(3, .4 * len(selection))))
                y = np.arange(len(selection))
                ax.hlines(y, selection.low, selection.high, color='#557889')
                ax.scatter(selection.delta_auroc, y, c='#28546D')
                ax.axvline(0, linestyle='--', color='.5')
                group_label = selection.models.mask(selection.models.str.count('[+]') > 1, 'All ten encoders')
                ax.set(yticks=y, yticklabels=group_label + ' · ' + selection.arm,
                       xlabel='Paired AUROC change', title='Top exploratory fusion comparisons')
                fig.tight_layout()
                plt.show()
        """),
        markdown("""
            ## Synthesis

            Strong reconstruction shows feature accessibility. An improvement from
            adding measured acoustics estimates incremental prediction value under the
            fitted models. Residual prediction describes the information left after
            removing one fitted acoustic dependence. None of these alone identifies
            a disease mechanism. Inspect the recording-quality and demographic
            sensitivity sections before comparing model scores.

        """),
        code("""
            from IPython.display import Markdown

            if not probes.empty and not diagnosis.empty:
                mask = probes.stratum.eq('All validation') & probes.method.eq('ridge')
                recovery = probes.loc[mask].groupby(['model', 'family']).r2.median().rename('median linear R²')
                residual = paired.loc[paired.stratum.eq('All validation')].copy()
                family_arms = residual.loc[residual.arm.str.startswith('Original embedding + family (')].copy()
                if len(family_arms):
                    family_arms['family'] = family_arms.arm.str.extract(r'family [(](.*)[)]')
                    family_arms = family_arms.join(recovery, on=['model', 'family'])
                    display(family_arms.sort_values('delta_auroc', ascending=False).head(15)
                            [['model', 'family', 'median linear R²', 'delta_auroc', 'low', 'high']].round(3))
                r = recovery.groupby('model').median()
                auc = diagnosis.loc[diagnosis.stratum.eq('All validation') &
                                    diagnosis.arm.eq('Original embedding')].set_index('model').auroc
                if len(r) >= 3:
                    observed = float(r.corr(auc, method='spearman'))
                    display(Markdown(f'Across {len(r)} encoders, rankings by family-median linear recovery '
                                     f'and diagnostic AUROC had a descriptive Spearman correlation of {observed:.2f}. '
                                     'These encoders share validation participants.'))
                if not layer_pd.empty:
                    best = layer_pd.loc[layer_pd.stratum.eq('All validation')].sort_values('auroc', ascending=False)
                    display(best.drop_duplicates('model')[['model', 'arm', 'auroc']].round(3))
                if not fusion.empty:
                    support = fusion.loc[fusion.stratum.eq('Age/sex matched') & fusion.low.gt(0)]
                    display(Markdown(f'{len(support)} fusion comparisons had a positive lower confidence bound '
                                     'in the matched sensitivity cohort. These comparisons are exploratory and '
                                     'involve overlapping model pairs.'))
            if status['model_probes']:
                print('Completed primary models:', ', '.join(status['model_probes']))
            if status['layer_probes']:
                print('Completed layer studies:', ', '.join(status['layer_probes']))
            if not status['cross_model_comparisons']:
                print('The model-pair and fusion stage has no verified result in this export.')
            if status['smoke']:
                print('These outputs are from a smoke cohort and do not establish research findings.')
        """),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate-root', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-execute', action='store_true')
    args = parser.parse_args()
    if args.aggregate_root:
        export(args.aggregate_root, args.smoke)
    name = '05_Acoustic_Expansion_Study_Smoke.ipynb' if args.smoke else '05_Acoustic_Expansion_Study.ipynb'
    report = cells('smoke' if args.smoke else 'development')
    interpretation = ROOT / 'docs/ACOUSTIC_EXPANSION_RESULTS.md'
    if not args.smoke and interpretation.is_file():
        report.append(markdown(interpretation.read_text().replace(
            '# Findings and research priorities', '## Findings and research priorities', 1)))
    write_notebook(name, report, not args.no_execute)


if __name__ == '__main__':
    main()
