#!/bin/bash
# Collects the saved fits of one stage into its summary file (regularization/summarize.py),
# which the notebooks read. Submitted by launch.sh after the fits.
#   sbatch --account=def-ibruce --export=ALL,STAGE=simulations regularization/cluster/reg_summarize.sbatch
#
#SBATCH --job-name=reg-summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=cluster/runs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -uo pipefail
REPO="$SLURM_SUBMIT_DIR"
WORK="$(dirname "$REPO")"
export XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg
cd "$REPO"
"$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python" regularization/summarize.py "$STAGE"
