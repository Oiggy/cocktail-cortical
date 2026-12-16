#!/bin/bash
# The regularization study, on a cluster LOGIN node, in the repo root. The notebooks in
# regularization/ run it for you over SSH (reg_results.check_results); by hand:
#   bash regularization/cluster/launch.sh check         # set up and check everything, submit nothing
#   bash regularization/cluster/launch.sh simulations   # simulated test cases
#   bash regularization/cluster/launch.sh real          # real Alice EEG
#   bash regularization/cluster/launch.sh all           # both
#   bash regularization/cluster/launch.sh language      # only the Alice cohort predictors (MFA + language model)
#   bash regularization/cluster/launch.sh summary-simulations   # only the summary (or summary-real)
# Checks on this node first (environment, inputs; nothing is fitted), so a problem shows
# here, then submits the jobs; the laptop can then be switched off. Slurm emails when
# each job ends. Results: dataset/alice/derivatives/results_regularization_factorial/
set -euo pipefail
STAGE="${1:-all}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$(dirname "$REPO")"
PY="$WORK/micromamba/envs/cocktail-cortical-unfreeze/bin/python"
export XDG_CACHE_HOME="$WORK/.cache" MPLBACKEND=Agg
cd "$REPO"
mkdir -p cluster/runs

# the environment with the eelbrain build every strategy is fitted with (boosting/unfreeze branch)
if [ ! -x "$PY" ] || ! "$PY" -c "import inspect, eelbrain; assert 'unfreeze' in inspect.signature(eelbrain.boosting).parameters" 2>/dev/null; then
    bash cluster/setup_unfreeze_env.sh
fi

case "$STAGE" in check|simulations|real|all|language|summary-simulations|summary-real) ;;
    *) echo "Unknown stage '$STAGE'" >&2; exit 2 ;;
esac

if [ "${STAGE#summary-}" != "$STAGE" ]; then
    SUM=$(sbatch --parsable --account=def-ibruce --export=ALL,STAGE="${STAGE#summary-}" regularization/cluster/reg_summarize.sbatch)
    echo "Submitted ${STAGE#summary-} summary: job $SUM"
    exit 0
fi

# The Alice predictors. The cohort predictors (level 3, needed by the simulations' base case and real levels 3-4)
# come from the language job: MFA alignment and the cohort model (regularization/alice_language.py), in their own
# environments (setup_language_env.sh; downloads, so it runs here on the login node, once). The job then makes every
# missing predictor. Without it, the acoustic and word predictors alone come from the predictors job.
cohort_ready() {
    "$PY" -c "import sys; sys.path.insert(0, 'regularization'); import alice; sys.exit(1 if alice.missing_predictors(alice.COHORT) else 0)"
}
language_env() {
    local need_mfa=1
    [ -f "$WORK/dataset/alice/derivatives/alignment/mfa/12.TextGrid" ] && need_mfa=0
    if { [ "$need_mfa" = 1 ] && [ ! -x "$WORK/micromamba/envs/alice-mfa/bin/mfa" ]; } || [ ! -x "$WORK/micromamba/envs/alice-lm/bin/python" ] \
            || [ -z "$(ls "$WORK"/MFA/pretrained_models/dictionary/* 2>/dev/null)" ] \
            || [ -z "$(ls -d "$WORK"/.cache/huggingface/hub/models--* 2>/dev/null)" ]; then
        echo "Setting up the language environments (once; downloads the aligner and language models) ..."
        bash regularization/cluster/setup_language_env.sh
    fi
}
PRED_DEP=""
predictors() {  # submits what makes the missing predictors, once; sets PRED_DEP for the jobs that need them
    [ -n "$PRED_DEP" ] && return 0
    if cohort_ready; then
        PRED=$(sbatch --parsable --account=def-ibruce regularization/cluster/reg_alice_predictors.sbatch)
        echo "Submitted Alice predictors: job $PRED"
    else
        language_env
        PRED=$(sbatch --parsable --account=def-ibruce regularization/cluster/reg_alice_language.sbatch)
        echo "Submitted Alice cohort predictors (alignment, cohort model, then every missing predictor): job $PRED"
    fi
    PRED_DEP="--dependency=afterok:$PRED"
}

if [ "$STAGE" = language ]; then  # always (re)makes the cohort model and the predictors from it
    language_env
    PRED=$(sbatch --parsable --account=def-ibruce regularization/cluster/reg_alice_language.sbatch)
    echo "Submitted Alice cohort predictors (alignment if missing, cohort model, word surprisal, predictors): job $PRED"
    exit 0
fi

if [ "$STAGE" = check ] && ! cohort_ready; then
    language_env
fi
if [ "$STAGE" = check ] || [ "$STAGE" = simulations ] || [ "$STAGE" = all ]; then
    N=$("$PY" regularization/run_simulations.py --list | wc -l)
    "$PY" - <<'PYEOF'
import sys; sys.path.insert(0, 'regularization')
import alice, reg_parameters as P, simulate
codes = [c for c in P.SIM_MODELS[P.SIM_BASE['model']] if not alice.missing_predictors([c])]
if not codes:
    print("simulations check: no Alice predictors made yet (the predictors job makes them first)")
else:
    P.SIM_MODELS['check'] = codes
    sim = simulate.simulate_subject({**P.SIM_BASE, 'minutes': 0.5, 'model': 'check'}, 1)
    missing = alice.missing_predictors(P.SIM_MODELS[P.SIM_BASE['model']])
    print(f"check OK: Alice predictors load; simulated EEG {sim['y'].x.shape}, {len(sim['xs'])} predictors"
          + (f"; not made yet (made before the simulations start): {', '.join(missing)}" if missing else ''))
PYEOF
fi
if [ "$STAGE" = simulations ] || [ "$STAGE" = all ]; then
    if ! "$PY" -c "import sys; sys.path.insert(0, 'regularization'); import alice, reg_parameters as P; sys.exit(1 if alice.missing_predictors(sorted({c for m in P.SIM_MODELS.values() for c in m})) else 0)"; then
        predictors
    fi
    SIM=$(sbatch --parsable --account=def-ibruce $PRED_DEP --array=0-$((N - 1)) regularization/cluster/reg_simulations.sbatch)
    echo "Submitted simulations: job $SIM ($N cases${PRED_DEP:+, after the predictors})"
    SUM=$(sbatch --parsable --account=def-ibruce --dependency=afterany:"$SIM" --export=ALL,STAGE=simulations regularization/cluster/reg_summarize.sbatch)
    echo "Submitted simulations summary: job $SUM (starts when the simulations end)"
fi

if [ "$STAGE" = check ] || [ "$STAGE" = real ] || [ "$STAGE" = all ]; then
    "$PY" regularization/run_real.py --check
fi
if [ "$STAGE" = real ] || [ "$STAGE" = all ]; then
    predictors
    NS=$("$PY" regularization/alice.py subjects | wc -w)
    REAL=$(sbatch --parsable --account=def-ibruce $PRED_DEP --array=0-$((NS - 1)) regularization/cluster/reg_real.sbatch)
    echo "Submitted real-data fits: job $REAL ($NS subjects, after the predictors)"
    SUMR=$(sbatch --parsable --account=def-ibruce --dependency=afterany:"$REAL" --export=ALL,STAGE=real regularization/cluster/reg_summarize.sbatch)
    echo "Submitted real-data summary: job $SUMR (starts when the fits end)"
fi
echo "Check with: squeue -u \$USER ; logs in cluster/runs/"
