#!/bin/bash
# Simulations of the regularization study: one array task per simulated test case
# (regularization/run_simulations.py --list), every strategy and simulated subject.
# Submitted by regularization/cluster/launch.sh. Each fit is saved as it finishes,
# so a resubmitted task only does what is missing.
#
#SBATCH --job-name=reg-sim
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=cluster/runs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
set -uo pipefail
REPO="$SLURM_SUBMIT_DIR"
WORK="$(dirname "$REPO")"
export XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg EELBRAIN_N_WORKERS="$SLURM_CPUS_PER_TASK"
PY="$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python"
cd "$REPO"
"$PY" regularization/run_simulations.py --case-index "$SLURM_ARRAY_TASK_ID"
