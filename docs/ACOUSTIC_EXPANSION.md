# Comprehensive mPower acoustic representation study

This follow-up uses the frozen development manifest from PR #3. The primary
analysis uses the original initial visits of all 4,126 development participants,
including the original 3,397 fitting and 729 validation participants. That unit
of analysis avoids weighting highly active participants more heavily and avoids
comparing repeat-visit pooling with first-visit predictions. The extraction
also supports processing all repeat recordings for recording-level coverage
and sensitivity studies. The sealed test remains outside every stage.

Participants contributed these recordings through the Parkinson mPower mobile
application as part of the Sage Bionetworks mPower study.
[mPower study](https://doi.org/10.1038/sdata.2016.11) ·
[Synapse project](https://www.synapse.org/mPower)

## Feature audit and definitions

Audio is decoded once under the frozen benchmark protocol. The study consumes
its first up to ten seconds of mono 16 kHz float PCM with native gain and no
peak normalization. AST and the full-context cache entries use the whole
span. The matched-window models see a partition of the same span through
two-second windows, with overlap when needed to cover the endpoint. A nonlinear
full-span descriptor can differ from a mean of per-window descriptors. This
study uses full-span acoustic targets for every encoder and documents each
encoder's context so this distinction remains visible.

The original feature audit covers 22 Praat fields on the full span, the same
22 on the longest tracked interval, 88 eGeMAPSv02 functionals, and 52 spectral,
energy and MFCC fields. The [existing dictionary](ACOUSTIC_FEATURES.md) lists
the Praat equations, units, settings and the spectral feature inventory.
The expansion preserves those original feature names. eGeMAPS comes from
verified full-span shards of the prior study, and ComParE 2016 uses the
vendor's 6,373 native functionals. Every ComParE name is preserved in the
supplementary tables. The corresponding vendor configurations specify each
low-level descriptor, functional and voicing rule.
[GeMAPS paper](https://doi.org/10.1109/TAFFC.2015.2457417) ·
[openSMILE feature-set reference](https://audeering.github.io/opensmile-python/usage.html#feature-sets)

| Measurement | Definition and units | Sustained-vowel interpretation and audit |
|---|---|---|
| Frame dynamic range | 20 log10 of the frame RMS 90th percentile divided by the 10th percentile, in dB. | The historical `estimated_snr_db` and flag are compatibility aliases for this number. Steady, clean phonation can have little dynamic range. The historical threshold has no environmental SNR interpretation. |
| Reference SNR | 10 log10 of (active mean square minus reference noise mean square) divided by reference noise mean square, in dB. | Requires the 150 ms at each recording edge to precede or follow detected voicing by at least 50 ms. Edge block powers must agree within 6 dB and be at least 10 dB below active power. Captured edges must reasonably approximate the same additive background. Unknown background gives a missing value. The method cannot recover SNR when a reference was never recorded. |
| Voicing, contiguous duration, clipping | Tracked fraction of Praat pitch frames, duration of longest contiguous tracked run in seconds, fraction of decoded samples with absolute amplitude ≥0.999. | Tracked pitch is a proxy for voicing. Contiguity says nothing about constancy of pitch or loudness. Codec and automatic gain can obscure upstream clipping. |
| Original Praat estimates | Autocorrelation at 10 ms, 60–500 Hz. Cycle-to-cycle perturbations use Praat's cross-correlation PointProcess, period factor 1.3 and amplitude factor 1.6. | Defined on sufficiently periodic frames. DDP is three times RAP and DDA three times APQ3 by definition. F0 range derives from max minus min, F0 CV derives from SD divided by mean, the voiced and unvoiced fractions are complements, and the converted NHR derives from mean dB HNR. Retain these relationships in the audit rather than interpreting them as independent evidence. |
| Original spectral estimates | 1,024-point magnitude STFT, 160-sample hop, 40 mel bins for 13 MFCCs. Each of 26 trajectories gets mean and population SD. | Flux here is the RMS of the difference between neighboring magnitude frames, sensitive to level. RMS, spectral flux and some other features can reflect hardware or gain. The first stored MFCC is coefficient zero of the DCT, with numbering starting at one in the column names. |
| Dynamic MFCC | First and second Savitzky–Golay derivatives across nine frames at 10 ms cadence. Per coefficient and derivative order, retain median, IQR and median absolute derivative. | Only use windows wholly within one pitch-tracked run. Discard derivative edges. These track short-time timbre changes even in one vowel. Units are coefficient per frame or per frame squared. |
| F0 and loudness modulation | Hann-windowed, linearly detrended periodogram of the longest tracked run. Integrate density in 0.5–3, 3–7 and 7–12 Hz. Relative 3–7 Hz power uses the sum of these three bands. | F0 contour is in semitones. Loudness contour is 30 ms waveform RMS in dB relative to full scale, so absolute SPL requires external calibration. Require 1.5 seconds of contiguous tracking for spectral summaries. This measures energy in a candidate tremor band. Vocal effort, vibrato and tracking artifacts can also contribute. |
| Smoothed CPP | Praat PowerCepstrogram with 60 Hz floor, 2 ms step, 5 kHz maximum and 50 Hz pre-emphasis. CPPS uses 10 ms and 1 ms smoothing in time and quefrency, 60–500 Hz peak search, 0.05 tolerance, parabolic interpolation, straight robust fit and tilt subtraction after smoothing. | Largest cepstral peak prominence averaged over time on the longest tracked span of at least 0.5 s. This specific parameterization can differ from the values obtained with validated AVQI settings. [Praat PowerCepstrogram](https://praat.org/manual/Sound__To_PowerCepstrogram___.html) · [Praat CPPS](https://praat.org/manual/PowerCepstrogram__Get_CPPS___.html) |
| PPE and additional contour dynamics | Convert F0 to semitones, center, estimate a covariance-method predictor with 100 ms of lags, and compute Shannon entropy of prediction residuals with fixed 0.05-semitone bins clipped at ±5 semitones. Also report median absolute Teager–Kaiser energy, spectral entropy and three Haar detail mean-square energies for F0 and loudness. | This is a specified PPE variant. Longest voiced run keeps gaps out of the regression and wavelets. A strong periodic modulation can give little whitening residual. Sex-reference F0 is the semitone offset from the median F0 of same-sex controls in the current fitting partition. Undefined sex or reference remains missing. [PPE motivation and formulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC3051371/) |
| GNE and band-noise proxies | Praat GNE with center frequencies 500–4500 Hz, 1000 Hz analysis bandwidth, 80 Hz step, and maximum valid lower-triangle band-pair correlation. VFER-style measurements use high/low 2500–6000 Hz versus 500–2500 Hz Hann spectral energy and Teager-weighted energy ratios in dB, plus within-band spectral entropy. | Use the longest tracked segment of at least 0.5 s. Band-energy proxies include harmonics and noise; a band ratio is not a calibrated measure of glottal turbulence. [Michaelis et al. GNE algorithm](https://citeseerx.ist.psu.edu/document?doi=0457dd95c33bdc38f5c0e7a96059a3fd556e4e6c&repid=rep1&type=pdf) · [Motivation for band-energy families](https://doi.org/10.1121/1.5100272) |
| eGeMAPS and ComParE | Native functionals. eGeMAPS contains pitch, loudness, perturbation, harmonicity, spectral, formant and segment summaries. ComParE expands the spectral, energy, voicing, cepstral and contour derivative summaries. | The original openSMILE naming and vendor aggregation are retained. Duration and count functionals depend on the input span. Formant bandwidths and measures that assume unvoiced interludes deserve caution for a sustained vowel. Finite extractor output alone does not establish physiological reliability. |

The per-feature audit checks coverage, nonzero training variation, diagnosis-group
quantiles, and a nearest rank correlate. Its redundancy calculation assigns missing
values the observed mean rank. This is an exploratory screening measure, especially
when features have uneven coverage. Direct embedding–feature correlations in the
analysis instead rerank on that feature's observed records. Tests use synthetic
sinusoids, implanted modulation, irregular F0 and known additive noise. For
the PD analysis, void measurements are imputed using exclusively fitting data.
For recovery scores, an undefined target does not contribute to its error.

## Analytical safeguards

The manifest and cache signatures are checked, and all participants and duplicate
components stay within one split. Fit-dependent preprocessing and estimators are
restricted to fitting participants. The two extra validation views cover ages 50–80
with disease counts matched within five-year age bands and recorded sex, and
recordings with at least one second of source pitch tracking and at most 1% clipping.
Every primary analysis still scores the original complete validation cohort.

Linear acoustic probes use train-fitted standardization and up to 96 embedding
principal components. The regularized nonlinear comparator maps these components
to 256 random Fourier features approximating an RBF kernel. Both use weighted
ridge with a shared predeclared penalty for the first sweep. Random Fourier
components have a different scale from principal components, so that diagnostic
alone cannot establish a general advantage of a linear readout. The secondary
`tuned_probes` stage refits feature scales and selects ridge penalties within
grouped training folds for both methods. The study reports all training-varying
targets with at least three observed training participants. Weak held-out scores
are retained. A highest absolute dimension-wise association is descriptive and
is expected to grow with the number of examined dimensions.

Residualization fits ridge from measured acoustics to the embedded representation,
then subtracts its prediction. Training inputs for the reconstructed-acoustic
classifier are generated in inner participant folds within each outer fitting
partition. A residual only removes fitted linear dependence. Model fusion uses
arithmetic averaging, nested out-of-fold logistic stacking and concatenation of
fitting-fold embedding components. Classification operating thresholds use
training out-of-fold scores, and uncertainty uses duplicate-component resampling.
Participant-level labels are observational and reported by participants.
CKA compares centered representations through normalized cross-covariance.
RSA here compares the ranked cosine distances between pairs of recordings.
Both metrics use training-fitted embedding PCs and the same validation people.
[CKA methods](https://proceedings.mlr.press/v97/kornblith19a.html) ·
[RSA methods](https://doi.org/10.3389/neuro.06.004.2008)

## Execution

Set the environment variables in `.env.example`, including a private output
directory `MPOWER_EXPANSION_ROOT` under the benchmark root. Use `--initial-only`
on all stages to prepare the coherent first-visit output tree. `--smoke` selects
64 development participants and a separate directory. The existing acoustic
interpretability and frozen benchmark caches must both be available.

1. Run `acoustic_expansion extract` as array indices 0–11, then `audit` after
   all twelve tasks succeed. The extraction jobs use 12 CPUs per shard.
2. Run `acoustic_expansion embed` as array indices 0–9 for existing caches.
   Run `acoustic_expansion_layers` on the GPU partition for those same indices
   to save pooled hidden outputs on the same original visits.
3. Run `analyze` after matching cache extraction and `layer_analysis` after
   matching GPU extraction. Both use model indices 0–9. Run `compare` after
   every primary model analysis completes. `cached_layer_analysis` uses
   available pretrained taps and can run independently of the GPU sweep.
   `repeatability` estimates feature stability between halves of recordings
   from 128 training participants. Run `tuned_probes` on model indices 0–9
   after matching cache extraction to compare linear and RBF probes on the
   same scale and with training-only penalty selection.
4. Export only reviewed aggregate files with
   `scripts/build_acoustic_expansion_notebook.py`. Private analysis paths
   retain recording IDs, per-participant predictions and raw layer matrices.
   Keep those artifacts in HPC storage.

The main run uses seed 20261112 and 500 participant-component bootstrap
replicates per comparison. These settings and the model list live in
[`configs/acoustic_expansion.yaml`](../configs/acoustic_expansion.yaml).
The scripts use the existing `pd_env` runtime, PyTorch, openSMILE, Parselmouth,
NumPy, SciPy, scikit-learn and pandas. The report adds Jupyter and Matplotlib.
For the production-first-visit scope, submit through `scripts/submit_mpower.sh`
and pass the stage and `--initial-only` to the template. For example,

```bash
MPOWER_SBATCH_ARRAY=0-11 bash scripts/submit_mpower.sh acoustic_expansion extract --initial-only
MPOWER_SBATCH_ARRAY=0-9 SBATCH_PARTITION="$MPOWER_GPU_PARTITION" bash scripts/submit_mpower.sh acoustic_expansion_layers --initial-only
python scripts/build_acoustic_expansion_notebook.py --aggregate-root "$MPOWER_EXPANSION_ROOT/initial_visits"
```

Set `MPOWER_GPU_PARTITION` to the site's GPU partition for the second example.
Pass the remaining stages as separate submissions with the dependencies in
steps 1–4. The GPU array requests one GPU, four CPUs, and 24 GB host memory per
model. The CPU template requests 12 CPUs and 32 GB per job. Model layer
extraction is the GPU-intensive step and took about 2–12 minutes per encoder
in this run. The run receipts in the development aggregate export validate the
manifest and feature signature. Full per-target dense layer scores stay under
`$MPOWER_EXPANSION_ROOT/initial_visits/layer_analysis/<model>/layer_probes.csv.gz`.
Public tables preserve all feature-level scores for the primary and tuned probes
and all dimension/PC rank maxima. The notebook summarizes the dense layer sweep
by feature family.

The reviewed December 9, 2026 outputs are under
`$MPOWER_BENCHMARK_ROOT/acoustic_expansion_20261209/initial_visits` on the HPC.
The Slurm job records cover extraction/audit (28921360, 28921366), existing caches
and full layers (28921374, 28921373), split halves (28922601), primary/tuned
probes (28922277, 28923111), layer analyses (28921388, 28922355), and comparison
(28922357).

[Executed report](../notebooks/05_Acoustic_Expansion_Study.ipynb) ·
[Findings and research priorities](ACOUSTIC_EXPANSION_RESULTS.md) ·
[Public development aggregates](results/acoustic_expansion/development)
