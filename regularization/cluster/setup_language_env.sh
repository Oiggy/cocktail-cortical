#!/bin/bash
# One-time setup on a cluster LOGIN node (needs the internet) for the Alice cohort predictors
# (regularization/alice_language.py). launch.sh runs it when something is missing; by hand, from the repo root:
#   bash regularization/cluster/setup_language_env.sh
# Makes, next to the repo:
#   micromamba/envs/alice-mfa   the Montreal Forced Aligner (conda-forge), only until the alignment is made
#   micromamba/envs/alice-lm    PyTorch (CPU), transformers and wordfreq, for the cohort model
#   MFA/                        MFA's english_us_arpa acoustic model, pronunciation dictionary and G2P model
#   .cache/huggingface/         the language model (reg_parameters.COHORT_LM, GPT-2 XL: about 6 GB)
# Compute nodes have no internet, so the job (reg_alice_language.sbatch) uses these copies.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$(dirname "$REPO")"
export MAMBA_ROOT_PREFIX="$WORK/micromamba" MFA_ROOT_DIR="$WORK/MFA" HF_HOME="$WORK/.cache/huggingface"
export XDG_CACHE_HOME="$WORK/.cache"
MM="$WORK/bin/micromamba"
[ -x "$MM" ] || { echo "No micromamba in $WORK/bin: run bash cluster/setup_env.sh first" >&2; exit 1; }
# pip only from PyPI (see cluster/setup_unfreeze_env.sh)
export PIP_CONFIG_FILE=/dev/null
unset PIP_FIND_LINKS PIP_NO_INDEX PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_PREFER_BINARY

# The aligner is needed only until the alignment exists (its TextGrids); the cohort model needs only its dictionary
if [ -f "$WORK/dataset/alice/derivatives/alignment/mfa/12.TextGrid" ] && [ -n "$(ls "$MFA_ROOT_DIR"/pretrained_models/dictionary/* 2>/dev/null)" ]; then
    echo "MFA alignment exists: the aligner's environment is not needed"
else
    if [ ! -x "$MAMBA_ROOT_PREFIX/envs/alice-mfa/bin/mfa" ]; then
        "$MM" create -y -n alice-mfa -c conda-forge "montreal-forced-aligner>=3.4,<4"
    fi
    "$MM" run -n alice-mfa mfa version
    MODEL=$("$MM" run -n alice-mfa python -c "import sys; sys.path.insert(0, '$REPO/regularization'); import reg_parameters as P; print(P.COHORT_MFA_MODEL)")
    for kind in acoustic dictionary g2p; do
        if [ -z "$(ls "$MFA_ROOT_DIR/pretrained_models/$kind/$MODEL".* 2>/dev/null)" ]; then
            "$MM" run -n alice-mfa mfa model download "$kind" "$MODEL"
        fi
    done
    echo "MFA models: $(ls "$MFA_ROOT_DIR"/pretrained_models/*/ | tr '\n' ' ')"
fi

if [ ! -x "$MAMBA_ROOT_PREFIX/envs/alice-lm/bin/python" ]; then
    "$MM" create -y -n alice-lm -c conda-forge python=3.12 "pytorch=*=cpu*" transformers safetensors pandas scipy numpy
fi
"$MM" run -n alice-lm python -m pip install -q "wordfreq>=3"
"$MM" run -n alice-lm python - <<PYEOF
import sys
sys.path.insert(0, '$REPO/regularization')
import reg_parameters as P
from transformers import AutoModelForCausalLM, AutoTokenizer
from wordfreq import word_frequency
AutoTokenizer.from_pretrained(P.COHORT_LM)
model = AutoModelForCausalLM.from_pretrained(P.COHORT_LM)
print(f"language model {P.COHORT_LM}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M parameters, ready")
print(f"wordfreq ready (the: {word_frequency('the', 'en'):.3f})")
PYEOF
echo "Language environments ready."
