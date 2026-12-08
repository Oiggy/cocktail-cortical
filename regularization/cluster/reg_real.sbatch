#!/bin/bash
# Real-data part of the regularization study: every strategy on the real cocktail EEG
# (regularization/run_real.py), then the predictor tests with every strategy, then the
# summary. Runs in the side-experiment copy of the dataset; the main analysis is not
# written to. Each result is saved as it finishes; after a TIMEOUT, submit again.
#
#SBATCH --job-name=reg-real
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=cluster/runs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -uo pipefail
REPO="$SLURM_SUBMIT_DIR"
WORK="$(dirname "$REPO")"
export XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg COCKTAIL_ANSWER="${COCKTAIL_ANSWER:-s}"
PY="$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python"
cd "$REPO"
bash cluster/make_unfreeze_root.sh || exit 1
"$PY" regularization/run_real.py || exit 1
if [ "${REG_TESTS:-1}" = 1 ]; then
    "$PY" regularization/run_real.py --tests || exit 1
fi
"$PY" regularization/summarize.py real
