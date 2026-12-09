#!/usr/bin/env python3
"""Export aggregate-only acoustic interpretation results as executed notebooks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / 'docs/results/acoustic_interpretability'
CORE = ('DONE.json', 'cohort.csv', 'coverage.csv', 'probes.csv', 'probe_increment.csv',
        'diagnosis.csv', 'diagnosis_increment.csv', 'reliance.json')
HEAR = ('DONE.json', 'cka.csv', 'parameters.csv', 'checkpoint_probes.csv', 'checkpoint_increment.csv')


def markdown(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def export(source, dest, names, smoke):
    receipt = json.loads((source / 'DONE.json').read_text())
    if receipt.get('test_labels_read') is not False:
        raise ValueError('Expected a development-only export')
    is_smoke = receipt.get('smoke', receipt.get('mode') == 'development smoke')
    if is_smoke != smoke:
        raise ValueError('Smoke and full exports must use separate destinations')
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(source / name, dest / name)
    return receipt


def setup(folder):
    return code(textwrap.dedent("""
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
    """) + f"\nresults = root / 'docs/results/acoustic_interpretability/{folder}'\n" + textwrap.dedent("""
        plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False,
                             'axes.spines.right': False, 'font.size': 10})
        colors = {'Whisper Large-v3': '#286179', 'WavLM Large': '#678148',
                  'HeAR': '#835487', 'AST': '#BA7139'}

        def table(name):
            return pd.read_csv(results / f'{name}.csv')

        def short_feature(name):
            family, descriptor = name.split('__', 1)
            descriptor = (descriptor.replace('semitoneFrom27.5Hz', ' semitones')
                          .replace('LocaldB', ' local dB').replace('Local', ' local')
                          .replace('_sma3nz', '').replace('_sma3', '').replace('_', ' '))
            return f'{descriptor} · {family if family == "eGeMAPS" else {"egemaps": "eGeMAPS", "praat": "Praat"}[family]}'

        def heatmap(grid, title, label, vmin=None, vmax=None, cmap='RdBu_r'):
            fig, ax = plt.subplots(figsize=(8, max(3, .34 * len(grid))))
            image = ax.imshow(grid, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set(xticks=np.arange(len(grid.columns)), xticklabels=grid.columns,
                   yticks=np.arange(len(grid)), yticklabels=grid.index, title=title)
            for i in range(len(grid)):
                for j in range(len(grid.columns)):
                    value = grid.iloc[i, j]
                    if np.isfinite(value):
                        position = image.norm(value)
                        ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                                color='white' if position < .16 or position > .84 else '#173047',
                                fontsize=8)
            fig.colorbar(image, ax=ax, label=label, shrink=.8)
            fig.tight_layout()
            plt.show()
    """))


def core_cells(folder, smoke):
    note = '**Smoke execution.** The stratified subset checks the pipeline. Full development estimates require the completed extraction and analysis.' if smoke else (
        'The full development cohort is paired with cached frozen embeddings. All validation results use '
        'the original first visits. The final test remains sealed.')
    return [
        markdown(f"""
            # Acoustic information in mPower audio embeddings

            {note}

            Which acoustic measurements can each representation recover? Does that information
            improve diagnosis predictions on the same participants after accounting for demographic
            and device information?
        """),
        setup(folder),
        markdown("""
            ## Cohort and target coverage

            The original development split determines eligibility. A visit can contribute to every
            target it supports. Low voicing and missing demographics remain visible in the coverage
            table. openSMILE contributes 88 eGeMAPSv02 descriptors and Praat contributes six targeted
            measurements. Descriptor values from the two-second context are averaged across valid
            windows of each recording. For predominantly voiced descriptors, windows with less
            than 0.10 seconds of detected voicing are treated as undefined for that descriptor.
        """),
        code("""
            receipt = json.loads((results / 'DONE.json').read_text())
            display(pd.DataFrame([{k.replace('_', ' '): receipt[k] for k in [
                'mode', 'recordings', 'participants', 'validation_initial_visits', 'test_labels_read']}]))
            display(table('cohort').rename(columns=lambda c: c.replace('_', ' ')))
            display(pd.DataFrame(receipt['representations']).T)
            display(pd.DataFrame(receipt['extractor_errors']).T.rename(columns=lambda c: c.replace('_', ' ')))

            coverage = table('coverage')
            coverage['valid share'] = coverage.valid_recordings / coverage.recordings
            focus = coverage.loc[coverage.family.ne('Additional eGeMAPS')
                                 & coverage.stratum.isin(['All development', 'Below 1 s or missing in source QC'])]
            summary = focus.groupby(['stratum', 'context', 'family'])['valid share'].agg(['median', 'min'])
            display(summary.mul(100).round(1).rename(columns={'median': 'median coverage %', 'min': 'minimum coverage %'}))
            grid = focus.loc[focus.context.eq('matched_2s')].pivot(
                index='feature', columns='stratum', values='valid share')
            grid.index = grid.index.map(short_feature)
            if len(grid):
                heatmap(grid.rename(columns={'All development': 'All development',
                                            'Below 1 s or missing in source QC': 'Low source voicing'}),
                        'Two-second acoustic target coverage', 'Valid recording share', 0, 1, 'YlGnBu')
        """),
        markdown("""
            ## Acoustic recovery on held-out participants

            Ridge probes use 96 or fewer train-fitted embedding principal components. Training
            includes repeated visits, weighted equally per person among observed visits for each acoustic
            target. Hyperparameters are chosen using three component-grouped training folds and their
            original initial visits. The nuisance controls use age, sex, device, app version, and
            duration. The shuffled control reassigns participant target means within training.

            A positive held-out R² means the probe improves squared error over the held-out target
            variance. The incremental panel compares a joint probe with the nuisance-only probe
            on identical observed validation rows. Intervals condition on the fitted models and use
            duplicate-component bootstrap. The q-values apply Benjamini–Hochberg correction to the
            paired cluster sign-flip tests across the model–descriptor panel.
        """),
        code("""
            probes = table('probes')
            first = probes.loc[probes.stratum.eq('All validation')]
            embedding = first.loc[first.probe.eq('Embedding')]
            summary = first.groupby(['representation', 'probe']).agg(
                median_r2=('r2', 'median'), median_spearman=('spearman', 'median'),
                minimum_validation_n=('validation_n', 'min')).reset_index()
            display(summary.round(3))
            grid = embedding.pivot(index='feature', columns='representation', values='r2')
            grid.index = grid.index.map(short_feature)
            heatmap(grid, 'Embedding-only acoustic recovery', 'Held-out R²', -.5, 1)
            gain = table('probe_increment')
            grid = gain.pivot(index='feature', columns='representation', values='delta_r2')
            grid.index = grid.index.map(short_feature)
            heatmap(grid, 'Acoustic recovery beyond nuisance covariates', 'Paired ΔR²', -.45, .45)
            display(gain.sort_values('delta_r2', ascending=False).head(18).round(3))
        """),
        code("""
            sensitivity = probes.loc[probes.probe.eq('Nuisance + embedding')].groupby(
                ['representation', 'family', 'stratum']).r2.median().unstack()
            display(sensitivity.round(3).rename_axis(columns='Median descriptor R²'))
        """),
        markdown("""
            ## PD prediction on the same initial visits

            Logistic heads use all training visits with equal total weight per participant.
            Transforms and grouped training-fold scoring use original initial visits. The age/sex sensitivity panel evaluates the
            same fitted heads on a balanced validation subset drawn within five-year age bins
            from ages 50 through 80 and within recorded sex. Both sets use participant-reported
            diagnosis. These are exploratory development comparisons.
        """),
        code("""
            diagnosis = table('diagnosis')
            display(diagnosis.sort_values(['stratum', 'auroc'], ascending=[True, False]).round(3))
            contrasts = table('diagnosis_increment')
            shown = contrasts.loc[contrasts.reference.eq('Demographics and device')
                                  & contrasts.metric.isin(['auroc', 'average_precision'])]
            shown = shown.loc[~shown.pipeline.str.contains(' + acoustics', regex=False)]
            fig, axes = plt.subplots(1, 2, figsize=(12, max(4, .42 * shown.pipeline.nunique())), sharey=True)
            names = shown.pipeline.drop_duplicates().to_list()
            for ax, (metric, data) in zip(axes, shown.groupby('metric', sort=True)):
                for i, (stratum, g) in enumerate(data.groupby('stratum', sort=False)):
                    y = np.array([names.index(k) for k in g.pipeline]) + .18 * (i - .5)
                    ax.hlines(y, g.ci_low, g.ci_high, color=['#2D678A', '#AE773C'][i], linewidth=1.5)
                    ax.scatter(g.delta, y, color=['#2D678A', '#AE773C'][i], label=stratum, s=18)
                ax.axvline(0, color='0.5', linewidth=1, linestyle='--')
                ax.set(title=metric.replace('_', ' ').title(), xlabel='Difference from demographics and device',
                       yticks=np.arange(len(names)),
                       yticklabels=[k.replace(' + demographics and device', '') for k in names])
            axes[-1].legend(loc='lower right', fontsize=8)
            fig.tight_layout()
            plt.show()
        """),
        markdown("""
            ## Classifier sensitivity to removing an acoustic subspace

            A family is chosen using training out-of-fold acoustic recovery from HeAR.
            The acoustic subspace is estimated in the training embeddings. The figure compares
            removal of that subspace with 20 random subspaces of the same rank, while holding the
            diagnostic head fixed. Acoustic probe R² is recomputed after each removal to verify its
            effect. Projection changes can also affect other correlated information.
        """),
        code("""
            details = json.loads((results / 'reliance.json').read_text())
            display(pd.DataFrame([{k: v for k, v in details.items() if k != 'paired_sensitivity'}]))
            if details['status'] == 'complete':
                effects = table('reliance')
                whole = effects.loc[effects.stratum.eq('All validation')]
                display(effects.loc[~effects.pipeline.str.startswith('Random')].round(3))
                fig, ax = plt.subplots(figsize=(7, 4))
                random = whole.loc[whole.pipeline.str.startswith('Random')]
                ax.scatter(random.acoustic_mean_r2, random.auroc, label='Rank-matched random removal', color='#8299A3')
                for name, color, marker in [('Fixed classifier', '#274E70', 's'),
                                            ('Acoustic removal', '#B05A44', 'D')]:
                    row = whole.loc[whole.pipeline.eq(name)]
                    ax.scatter(row.acoustic_mean_r2, row.auroc, label=name, color=color, marker=marker, s=65)
                ax.set(xlabel='Mean held-out acoustic R² for the selected targets', ylabel='Held-out PD AUROC')
                ax.legend()
                fig.tight_layout()
                plt.show()
                display(pd.DataFrame(details['paired_sensitivity']).round(3))
        """),
    ]


def hear_cells(folder, ready):
    opening = [
        markdown("""
            # HeAR representation changes after PD adaptation

            The analysis uses identical original initial visits and identical two-second windows
            for pretrained HeAR, the selected full-tuned checkpoint, and the selected LoRA
            checkpoint. Linear centered kernel alignment (CKA) measures similarity of the
            representation geometry. Acoustic probes ask how much of each measured feature can
            be recovered from each checkpoint.
        """),
        setup(folder),
    ]
    if not ready:
        return opening + [markdown('The checkpoint comparison is pending. This notebook will show the tables and figures after both verified checkpoint extractions are available.')]
    return opening + [
        markdown("""
            ## Checkpoints and representation geometry

            The parameter counts include the encoder and pooler. The LoRA count includes the
            added adapter parameters. Validation predictions were reproduced from the extracted
            embeddings and the corresponding saved head before comparing representations.
        """),
        code("""
            display(table('parameters'))
            cka = table('cka')
            order = ['Pretrained HeAR', 'Full-tuned HeAR', 'LoRA HeAR']
            for scope, data in cka.groupby('scope', sort=False):
                print(f'{scope} · {data.participants.iloc[0]:,} participants')
                grid = data.pivot(index='source', columns='target', values='linear_cka').reindex(index=order, columns=order)
                heatmap(grid, scope, 'Linear CKA', 0, 1, 'YlGnBu')
        """),
        markdown("""
            ## Which acoustic information changed?

            Each probe is fitted with the same training initial visits and evaluated on the same
            validation initial visits. These checkpoint-specific differences are exploratory because
            the full and LoRA epochs were selected using this development validation cohort.
        """),
        code("""
            probes = table('checkpoint_probes')
            actual = probes.loc[probes.probe.eq('Embedding')]
            values = actual.pivot(index='feature', columns='representation', values='r2').reindex(columns=order)
            values.index = values.index.map(short_feature)
            heatmap(values, 'Acoustic recovery from matched HeAR checkpoints', 'Held-out R²', -.5, 1)
            change = values[order[1:]].subtract(values[order[0]], axis=0)
            bound = max(.05, abs(change).max().max())
            heatmap(change, 'Change relative to the pretrained representation', 'ΔR²', -bound, bound)
            display(actual[['representation', 'family', 'feature', 'validation_n', 'r2',
                            'ci_low', 'ci_high', 'mae', 'spearman']].round(3))
            increments = table('checkpoint_increment')
            display(increments.sort_values('delta_r2', key=abs, ascending=False).head(20).round(3))
        """),
    ]


def write_notebook(name, cells, execute):
    import jupyter_client
    from nbclient import NotebookClient

    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'aggregate_only': True,
        'final_test': 'sealed',
    })
    if execute:
        with tempfile.TemporaryDirectory(prefix='mpower-probes-kernel-') as directory:
            kernel = Path(directory) / 'mpower-report'
            kernel.mkdir()
            (kernel / 'kernel.json').write_text(json.dumps({
                'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                'display_name': 'mPower report', 'language': 'python'}))
            specs = jupyter_client.kernelspec.KernelSpecManager(kernel_dirs=[directory])
            manager = jupyter_client.KernelManager(kernel_name='mpower-report', kernel_spec_manager=specs)
            try:
                NotebookClient(notebook, timeout=180, km=manager, kernel_name='mpower-report',
                               resources={'metadata': {'path': str(ROOT)}}).execute()
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
    notebook.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    for i, cell in enumerate(notebook.cells):
        cell['id'] = hashlib.sha256((name + str(i) + cell.source).encode()).hexdigest()[:12]
        cell.metadata.pop('execution', None)
    nbf.validate(notebook)
    nbf.write(notebook, ROOT / 'notebooks' / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aggregate', type=Path)
    parser.add_argument('--hear-aggregate', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-execute', action='store_true')
    options = parser.parse_args()
    folder = 'smoke' if options.smoke else 'development'
    target = PUBLIC / folder
    if options.aggregate:
        export(options.aggregate, target, CORE, options.smoke)
        optional = options.aggregate / 'reliance.csv'
        if optional.is_file() and json.loads((target / 'reliance.json').read_text())['status'] == 'complete':
            shutil.copyfile(optional, target / optional.name)
    if options.hear_aggregate:
        header = export(options.hear_aggregate, target / 'hear', HEAR, options.smoke)
        if (target / 'DONE.json').is_file():
            core = json.loads((target / 'DONE.json').read_text())
            if any(core[k] != header[k] for k in ('manifest_sha256', 'extraction_signature')):
                raise ValueError('The notebook inputs were generated from different snapshots')
    if (target / 'DONE.json').is_file():
        write_notebook('03_Acoustic_Probing.ipynb', core_cells(folder, options.smoke), not options.no_execute)
    write_notebook('04_HeAR_Representation_Changes.ipynb',
                   hear_cells(folder + '/hear', (target / 'hear/DONE.json').is_file()), not options.no_execute)


if __name__ == '__main__':
    main()
