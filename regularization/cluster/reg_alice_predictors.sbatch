#!/bin/bash
# Makes the Alice predictors that are missing (regularization/alice.py predictors): acoustic
# (gammatone) and word predictors for the 12 segments. Fast when they exist already.
# Submitted by regularization/cluster/launch.sh before the real-data fits.
#
#SBATCH --job-name=reg-pred
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=cluster/runs/%x-%j.out
#SBATCH --mail-type=FAIL
set -uo pipefail
REPO="$SLURM_SUBMIT_DIR"
WORK="$(dirname "$REPO")"
export XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg
cd "$REPO"
"$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python" regularization/alice.py predictors
