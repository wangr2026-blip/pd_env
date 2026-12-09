#!/usr/bin/env bash
#SBATCH --job-name=mpower_acoustic_expansion
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
set -euo pipefail
umask 077
stage="${1:?Specify extract, audit, embed, or analyze}"
shift
case "$stage" in
  extract|repeatability) export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
           export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/mpower-numba-${UID}"
           mkdir -p "$NUMBA_CACHE_DIR"
           python="${MPOWER_PYTHON:?Set MPOWER_PYTHON}" ;;
  *) export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
     export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS" MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
     python="${MPOWER_BENCHMARK_PYTHON:?Set MPOWER_BENCHMARK_PYTHON}" ;;
esac
exec "$python" -u scripts/run_acoustic_expansion.py "$stage" "$@"
