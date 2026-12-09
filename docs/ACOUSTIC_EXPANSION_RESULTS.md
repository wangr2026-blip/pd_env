# Findings and research priorities

## What the encoders learned to represent

The audit found 6,665 measured features with usable training variation among
4,126 initial visits. The probes add one sex-reference pitch measurement fitted
within training partitions. All ten encoders were scored on the same frozen
development split. Each recovery score uses the recordings on which its target
is defined. For example, environmental reference SNR was available for 151
recordings overall and 25 in validation. The recording-quality families are
particularly sensitive to differences in coverage between descriptors.

- **Pitch and cepstral prominence are strongly accessible.** Whisper Large-v3
  recovered mean pitch with validation R² 0.923, Spearman ρ 0.919, and mean
  absolute error 8.4 Hz. AST recovered CPPS with R² 0.869 and ρ 0.935. Both
  measurements can reflect speaker traits, phonation, and recording conditions.
  High recovery alone establishes accessibility of the measurement.
- **AST, WavLM Large, and Whisper Large-v3 had the highest target-wise median
  tuned linear R²** at 0.303, 0.286, and 0.278. These medians weight each descriptor
  equally and are dominated by ComParE. Whisper Large-v3 recovered dynamic MFCCs
  and band-noise proxies with median linear Spearman ρ of 0.813 and 0.838.
  Jitter and shimmer, temporal dynamics, and tremor-band summaries were generally
  less recoverable. Within-vowel halves retained median rank agreement of
  about 0.54 for dynamic MFCCs and 0.48 for modulation. Short-span estimator
  variability and real vowel dynamics both contribute to this measurement limit.
- **Matched-scale tuning still favored the tested linear probe.** Over 66,660
  finite model–target pairs, the random Fourier RBF probe beat ridge on 1,275
  pairs and improved R² by more than 0.05 on 203. Median RBF minus ridge R² was
  −0.128. One larger gain came from a low percentile of spectral roll-off in
  robust wav2vec 2.0 Large (−0.090 to 0.335). Whisper Medium estimated reference
  SNR better with RBF (0.136 to 0.310) on the sparse valid set. Treat individual
  gains as exploratory. The nonlinear comparison tests one kernel approximation
  and does not bound what larger or differently regularized nonlinear models can read.

## What helped diagnose reported PD in development

The original measured acoustic features reached AUROC 0.806 with logistic
regression. Expanded conventional acoustics reached 0.841 with the same type of
head (paired change +0.036, 95% interval +0.009 to +0.062) and 0.850 with gradient
boosting. A spectral, cepstral, and formant combination reached 0.821. Spectral
features alone reached 0.775, and ComParE alone reached 0.804. Combining measured
ComParE with the expanded conventional set reached 0.817 at this training size.
Long lists of overlapping functionals can add estimation variance. Explicitly
adding all measured conventional acoustics to AST, Whisper Large-v3, or WavLM Large
had paired intervals spanning zero. Weaker backbones sometimes benefited from
individual families. For example, measured spectral features added 0.071 AUROC to
wav2vec 2.0 Base in pooled validation (95% interval +0.037 to +0.104). Its
modulation/tremor family had median reconstruction R² near zero and added 0.050
AUROC (+0.020 to +0.078). Across ten encoders, the rank correlation between overall
family-median recovery and pooled PD AUROC was 0.92. Across 140 encoder–family
pairs, the pooled rank correlation between family recovery and the gain from
adding that family was −0.40. It was 0.06 after age/sex matching. Encoders and
families share evaluation participants and acoustic targets. These descriptive
associations motivate testing weakly recovered features on a new cohort.

For AST, cross-fitted reconstructed conventional features scored 0.877 versus
0.878 for its original embedding. For Whisper Large-v3, the equivalent scores
were 0.882 and 0.876, with a paired interval of −0.002 to +0.013. Using reconstructed
features plus ComParE gave 0.876. This suggests the reconstruction directions
preserve much of the discrimination of the frozen head. A collection of linear
readouts can preserve embedding directions correlated with many acoustic and
demographic properties, even when individual measurements are inaccurate.

The measurable-acoustic-predictable component reached 0.847 for Whisper Large-v3.
Its linear acoustic residual reached 0.703 (paired change −0.174, 95% interval
−0.220 to −0.129). Across the ten encoders the residuals scored 0.593–0.703 on the
original validation cohort. Whisper Large-v3 retained 0.539 on the descriptive
above-chance AUROC scale. Residual age R² decreased from 0.448 to 0.096 for that
model and from 0.443 to 0.131 for WavLM Large. Remaining prediction can reflect
retained acoustic dependence, demographic differences, device effects, or timing
information that the summaries miss. The reported experiments do not establish
how much of the score any one of these mechanisms caused.
The re-probe covers the 293 conventional targets used for subtraction. For
Whisper Large-v3 their median R² changed from 0.572 to −0.010, and median
Spearman ρ changed from 0.782 to −0.025. This supports substantial removal of
linear acoustic recoverability under the fitted probe. Nonlinear residualization
and nonlinear re-probing were outside this completed residual analysis.

## Which conclusions survived sensitivity analysis

Background metadata alone reached AUROC 0.934 on all 729 validation participants
and 0.518 on the 112 age/sex-matched participants. Whisper Large-v3 fell from
0.876 to 0.700, and its residual changed from 0.703 to 0.655. The matched residual
contrast had a wide interval (−0.146 to +0.050). Expanded boosted acoustics reached
0.644 in the matched cohort. The 715-recording source voicing/clipping cohort
retained the major pooled results. This screen checks those two technical quality
criteria and covers nearly the same people. Matching changes both the cohort and
its demographic balance, so the entire AUROC change cannot be assigned to age or
sex. The matched analysis has 56 participants in each class and limited precision.

## Layers and cross-model complementarity

Pooled, exploratory block maxima differed across encoders. Examples include AST
block 8 at 0.890, WavLM Large block 12 at 0.867, and HuBERT Large block 3 at 0.853.
Their highest-scoring matched blocks were 12, 19, and 22, respectively. Different
feature families also peaked at different depths. The blocks were inspected on
validation, so maxima are descriptive. Selecting a layer for a subsequent model
requires training-fold comparison and a fresh evaluation.

Across the 45 model pairs, linear CKA ranged from 0.163 to 0.893, and RSA ranged
from 0.165 to 0.831. Whisper Medium and Small had the most similar CKA geometry.
The two wav2vec 2.0 variants had the least similar CKA geometry. Validation
classification agreement ranged from 0.594 to 0.827. Geometry, agreement, and
error overlap characterize where models differ. Fusion with training-selected
comparators tests whether those differences improve diagnosis under this protocol.
AST plus Whisper Large-v3 mean probabilities improved pooled AUROC by 0.019
(95% paired interval +0.007 to +0.033) versus AST. The AST plus WavLM Large
logistic stack improved pooled AUROC by 0.031 (+0.015 to +0.046) versus WavLM
Large. The all-ten stack improved pooled AUROC by 0.037 (+0.021 to +0.054).
All 138 matched fusion intervals included zero. These results support limited
predictive complementarity on the pooled cohort and leave generalization to
a demographically balanced cohort unresolved.

## Ranked experiments for the next study

| Priority | Candidate | Evidence, cost, and decision criterion |
|---|---|---|
| 1 | Learned layer aggregation | Moderate cost using cached blocks. Clinical and acoustic peaks vary with depth and sensitivity cohort. Use grouped training folds to ask whether aggregation improves on a training-selected single layer under demographic matching. |
| 2 | Multi-model fusion | Low cost to retest cached scores, higher inference cost. AST with Whisper Large-v3 or WavLM Large produced small paired gains on pooled validation. Require a paired gain above the training-selected single encoder in a fresh matched cohort. |
| 3 | Improved temporal pooling | Moderate cost. Split-half variation and weaker recovery of contour summaries justify comparing voiced-region, trajectory, and temporal pooling on the same audio. First test whether any improvement survives recording quality and repeat-visit sensitivity. |
| 4 | Concept-residual model | Moderate cost and high interpretability value. The conventional-acoustic component carries substantial signal and the residual is uncertain under matching. Compare nonlinear acoustic adjustment and repeat the residual feature probes before attributing its prediction to new concepts. |
| 5 | Acoustic auxiliary supervision | Moderate to high training cost. Start with repeatable acoustic targets that add predictive value in a separate cohort, since CPPS and mean pitch are already strongly accessible. |
| 6 | Concept bottleneck | Moderate cost. Reconstructed features preserve much diagnostic discrimination, but many concepts overlap or track demographics. Test calibrated, stable concepts with individual error and missingness audits before relying on a bottleneck. |
| 7 | Disease-specific contrastive learning | High training and evaluation cost. The first-visit analysis provides no direct comparison of training objectives. An informative study would use participant-disjoint folds and prevent age, device, and repeated speaker identity from defining easy pairs. |
| 8 | Sparse autoencoder interpretation | High analysis cost. If residual prediction replicates, fit sparse dictionaries on training-only residuals and validate candidate directions against independently measured temporal, demographic, and recording attributes. Then perturb the directions and assess paired changes in diagnostic scores on new participants. Stable, replicated directions could motivate targeted physiological measurements. |

First, predeclare the best single-layer comparator and one lightweight fusion
comparison, then evaluate these choices on a fresh participant-disjoint cohort
with adequate age/sex overlap. Use repeat recordings to check whether acoustic
associations persist within a speaker and across sessions. The current results
come from one development split and a series of correlated comparisons. Bootstrap
intervals reflect evaluation sampling for the fitted models. They do not include
training-seed variability or multiple-comparison adjustment. The final test stayed
sealed, and the new analyses did not train any of the proposed architectures.
