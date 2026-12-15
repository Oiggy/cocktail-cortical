#!/bin/bash
# The regularization study, on a cluster LOGIN node, in the repo root. The notebooks in
# regularization/ run it for you over SSH (reg_results.check_results); by hand:
#   bash regularization/cluster/launch.sh check         # set up and check everything, submit nothing
#   bash regularization/cluster/launch.sh simulations   # simulated test cases
#   bash regularization/cluster/launch.sh real          # real Alice EEG
#   bash regularization/cluster/launch.sh all           # both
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

case "$STAGE" in check|simulations|real|all|summary-simulations|summary-real) ;;
    *) echo "Unknown stage '$STAGE'" >&2; exit 2 ;;
esac

if [ "${STAGE#summary-}" != "$STAGE" ]; then
    SUM=$(sbatch --parsable --account=def-ibruce --export=ALL,STAGE="${STAGE#summary-}" regularization/cluster/reg_summarize.sbatch)
    echo "Submitted ${STAGE#summary-} summary: job $SUM"
    exit 0
fi

if [ "$STAGE" = check ] || [ "$STAGE" = simulations ] || [ "$STAGE" = all ]; then
    N=$("$PY" regularization/run_simulations.py --list | wc -l)
    "$PY" - <<'PYEOF'
import sys; sys.path.insert(0, 'regularization')
import reg_parameters as P, simulate
from analysis_paths import predictor_dir
sim = simulate.simulate_subject({**P.SIM_BASE, 'minutes': 0.5, 'model': 'overt-masked', 'truth': 'all'}, 1, predictor_dir())
print(f"check OK: cocktail predictors load; simulated EEG {sim['y'].x.shape}, {len(sim['xs'])} predictors")
PYEOF
fi
if [ "$STAGE" = simulations ] || [ "$STAGE" = all ]; then
    SIM=$(sbatch --parsable --account=def-ibruce --array=0-$((N - 1)) regularization/cluster/reg_simulations.sbatch)
    echo "Submitted simulations: job $SIM ($N cases)"
    SUM=$(sbatch --parsable --account=def-ibruce --dependency=afterany:"$SIM" --export=ALL,STAGE=simulations regularization/cluster/reg_summarize.sbatch)
    echo "Submitted simulations summary: job $SUM (starts when the simulations end)"
fi

if [ "$STAGE" = check ] || [ "$STAGE" = real ] || [ "$STAGE" = all ]; then
    "$PY" regularization/run_real.py --check
fi
if [ "$STAGE" = real ] || [ "$STAGE" = all ]; then
    PRED=$(sbatch --parsable --account=def-ibruce regularization/cluster/reg_alice_predictors.sbatch)
    echo "Submitted Alice predictors: job $PRED"
    NS=$("$PY" regularization/alice.py subjects | wc -w)
    REAL=$(sbatch --parsable --account=def-ibruce --dependency=afterok:"$PRED" --array=0-$((NS - 1)) regularization/cluster/reg_real.sbatch)
    echo "Submitted real-data fits: job $REAL ($NS subjects, after the predictors)"
    SUMR=$(sbatch --parsable --account=def-ibruce --dependency=afterany:"$REAL" --export=ALL,STAGE=real regularization/cluster/reg_summarize.sbatch)
    echo "Submitted real-data summary: job $SUMR (starts when the fits end)"
fi
echo "Check with: squeue -u \$USER ; logs in cluster/runs/"
