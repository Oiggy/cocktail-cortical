#!/bin/bash
# Real-data part of the regularization study (Alice EEG): one array task per subject, every
# model level whose predictors are made and every strategy (regularization/run_real.py).
# Submitted by regularization/cluster/launch.sh after the predictors job. Each fit is saved
# as it finishes, so a resubmitted task only does what is missing.
#
#SBATCH --job-name=reg-real
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=cluster/runs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
set -uo pipefail
REPO="$SLURM_SUBMIT_DIR"
WORK="$(dirname "$REPO")"
export XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg EELBRAIN_N_WORKERS="$SLURM_CPUS_PER_TASK"
PY="$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python"
cd "$REPO"
SUBJECTS=($("$PY" regularization/alice.py subjects))
REG_SUBJECTS="${SUBJECTS[$SLURM_ARRAY_TASK_ID]}" "$PY" regularization/run_real.py
