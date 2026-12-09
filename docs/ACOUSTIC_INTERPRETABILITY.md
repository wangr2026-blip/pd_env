# Acoustic interpretability on the mPower development cohort

The pipeline uses the immutable development snapshot referred to by
`configs/acoustic_interpretability.yaml`. It retains all 53,122 cached
recordings, their original 4,126 participants, and the original 729 initial
validation assessments. The source voicing threshold and demographic
availability are reported as strata. Only the exact-span validity of an
individual measurement determines whether that recording contributes to its
acoustic probe. The manifest validator rejects sealed and duplicate-linked
split violations.

For each waveform, the extractor uses the first up to ten seconds and its
endpoint-anchored overlapping two-second windows. Full-context and window-mean
acoustics are stored separately. The paired tables contain all 88 openSMILE
eGeMAPSv02 functionals and six Praat targets. A small minimum amount of
Praat-tracked voicing (0.10 s per window) masks voiced descriptor defaults and
uninformative perturbation values. Predeclared probes cover 16 representatives
from pitch, perturbation, harmonicity, spectral shape, and loudness. Each
descriptor has its own validity mask and sample count. Recordings remain
available to the PD comparisons even when one or more descriptors are missing.

The acoustic probes fit repeated training visits with equal participant
weights among each target's observed visits and select regularization on
canonical initial visits in three participant/component-grouped training
folds. Embedding standardization and PCA use only canonical fitting visits.
The demographic-adjusted probes use the same held-out target rows to estimate
incremental R² above nuisance covariates. The diagnosis panel fits comparable logistic heads on all training visits with
equal total person weight. It evaluates the original first validation visits
across the full cohort and within age/sex overlap. Its matched subset is built within
validation using five-year age bins and sex, with equal PD and control counts
within each retained stratum. Reported intervals condition on fitted models
and the observed development participants. The reliance pilot removes a
train-estimated acoustic subspace from HeAR with the head held fixed and
compares equal-rank random removals. It estimates sensitivity to the
representation intervention.

The HeAR checkpoint comparison uses the same initial visits and the same
native windows throughout. Re-extracted validation embeddings must reproduce
the saved checkpoint predictions before comparison. Full and LoRA epochs were
selected on the same development validation cohort used here. CKA quantifies
geometry and the matched acoustic probes measure changes in recovery.

## HPC execution

Set the standard environment variables from `.env.example` and choose a new
`MPOWER_INTERPRETABILITY_ROOT` under `MPOWER_BENCHMARK_ROOT`. Input snapshots
are configurable. The runner validates the manifest, model cache signatures,
ordered recording IDs, and stage completion. Run once per stage and
output directory. Choose the local partition and resource parameters for the cluster.

```bash
export MPOWER_SBATCH_ARRAY=0-11%8
bash scripts/submit_mpower.sh acoustic_interpretability features
unset MPOWER_SBATCH_ARRAY

# Submit analyze after every feature shard succeeds.
bash scripts/submit_mpower.sh acoustic_interpretability analyze

# Use the GPU partition and request one GPU per checkpoint job.
SBATCH_PARTITION=gpuq SBATCH_GRES=gpu:1 bash scripts/submit_mpower.sh acoustic_interpretability hear --method hear_lp_full
SBATCH_PARTITION=gpuq SBATCH_GRES=gpu:1 bash scripts/submit_mpower.sh acoustic_interpretability hear --method hear_lp_lora

# Submit compare_hear after the feature array and both HeAR jobs succeed.
bash scripts/submit_mpower.sh acoustic_interpretability compare_hear
```

Use `MPOWER_SBATCH_DEPENDENCY=afterok:<job_id>` to enforce each dependency.
A smoke run uses `--smoke` and one array task or a standalone CPU job for
feature extraction. The smoke artifacts are written under a separate
`smoke` directory. Only the reviewed aggregate CSV and JSON files are exported
to the repository. Audio, feature rows, embeddings, and checkpoints stay in the
private HPC output directory.

## Reports

With the report Python dependencies installed, export the reviewed aggregate
tables and execute both notebooks.

```bash
python scripts/build_acoustic_interpretability_notebooks.py \
  --aggregate "$MPOWER_INTERPRETABILITY_ROOT/aggregate" \
  --hear-aggregate "$MPOWER_INTERPRETABILITY_ROOT/aggregate_hear"
```

Once the aggregates are exported, regenerate the notebooks by running the
same command without arguments. The saved notebooks contain tables, figures,
and the code used to generate them.

## Verified December 9, 2026 run

Feature array 28914420 completed all 12 shards with one manifest and extraction
signature. HeAR jobs 28914139 and 28914156 completed full and LoRA embedding
extraction and reproduced the stored validation predictions. Job 28916778
completed the float64 CKA and paired checkpoint probe comparison. Job 28916929
completed the final cohort analysis with no convergence warnings. The separate
feature and analysis smoke jobs were 28914421 and 28914449.

The production report uses all 53,122 development recordings and all original
729 validation assessments. Comparisons within age/sex overlap use 112 of those
assessments, with 56 participants per diagnosis. The aggregate snapshots are in
`docs/results/acoustic_interpretability/development/`.
