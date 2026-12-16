#!/bin/bash
# The Alice cohort predictors (regularization/alice_language.py): MFA phoneme alignment, the context-based cohort
# model (GPT-2 XL), then every Alice predictor that is missing (regularization/alice.py predictors).
# Needs regularization/cluster/setup_language_env.sh once (launch.sh runs it). Submitted by launch.sh.
#
#SBATCH --job-name=reg-lang
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=cluster/runs/%x-%j.out
#SBATCH --mail-type=FAIL
set -euo pipefail
REPO="$SLURM_SUBMIT_DIR"
WORK="$(dirname "$REPO")"
export MAMBA_ROOT_PREFIX="$WORK/micromamba" MFA_ROOT_DIR="$WORK/MFA" HF_HOME="$WORK/.cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg
MM="$WORK/bin/micromamba"
LM="$MAMBA_ROOT_PREFIX/envs/alice-lm/bin/python"
cd "$REPO"
echo "$(date '+%F %T') 1. corpus for MFA"
"$LM" regularization/alice_language.py corpus
read -r CORPUS OUT < <("$LM" regularization/alice_language.py paths)
MODEL=$("$LM" -c "import sys; sys.path.insert(0, 'regularization'); import reg_parameters as P; print(P.COHORT_MFA_MODEL)")
if [ -f "$OUT/12.TextGrid" ] && [ "${REDO_ALIGNMENT:-0}" != 1 ]; then
    echo "$(date '+%F %T') 2. MFA alignment: made already ($OUT), kept (REDO_ALIGNMENT=1 makes it again)"
else
    echo "$(date '+%F %T') 2. MFA alignment"
    TMP="${SLURM_TMPDIR:-/tmp}/mfa-$SLURM_JOB_ID"
    "$MM" run -n alice-mfa mfa align --clean --overwrite --single_speaker -j "$SLURM_CPUS_PER_TASK" \
        --temporary_directory "$TMP" --g2p_model_path "$MODEL" "$CORPUS" "$MODEL" "$MODEL" "$OUT"
fi
echo "$(date '+%F %T') 3. context-based cohort model"
"$LM" regularization/alice_language.py cohort
echo "$(date '+%F %T') 4. predictors"
"$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python" regularization/alice.py predictors
echo "$(date '+%F %T') done"
