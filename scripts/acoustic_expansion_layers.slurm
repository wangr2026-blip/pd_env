#!/usr/bin/env bash
#SBATCH --job-name=mpower_expansion_layers
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${MPOWER_BENCHMARK_PYTHON:?Set MPOWER_BENCHMARK_PYTHON}" -u scripts/run_acoustic_expansion.py layers "$@"
