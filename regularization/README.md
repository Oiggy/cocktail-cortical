# Regularization strategies in the boosting framework for TRF estimation

Implements the research plan "Regularization Study: Research Plan" (shared Google Doc). The study systematically
compares regularization strategies in eelbrain's boosting algorithm for TRF estimation, to answer: **under what
data conditions (signal quality, model complexity, TRF shape, predictor structure) does each regularization
configuration perform best?**

Two halves:

- **Simulations** with semi-synthetic EEG (real cocktail-party predictors + designed ground-truth TRFs + 1/f noise):
  known TRFs, so we measure recovery accuracy, not only prediction.
- **Real cocktail EEG**: no ground truth, so we measure prediction, split-half reliability, and whether the main
  analysis's conclusions depend on the strategy.

Goal: a practical, condition-dependent guide for choosing regularization settings.

## 1. Regularization strategies (12): a full factorial design

Defined in `reg_parameters.STRATEGIES`. Agreed with Christian Brodbeck on 2026-12-14: three regularization
controls, tested on their own and in every combination (full factorial design, 3 x 2 x 2 = 12 strategies).

| Factor | Levels | What it does |
|---|---|---|
| Stopping | `global` / `ss` / `unfreeze` | global: all predictors stop together; selective (`ss`): each predictor stops on its own; `unfreeze`: selective stopping, and stopped predictors may start again |
| Error | `l2` / `l1` | squared error vs absolute error (less pulled by outliers) |
| Basis | off / `-basis` | no smoothing vs a 50 ms Hamming basis (temporal smoothing of the TRF) |

Fixed for every strategy: step size `delta=0.005`, no step halving, the same cross-validation split.

| # | Strategy | Stopping | Error | Basis |
|---|---|---|---|---|
| 1 | `global-l2` (reference) | global | L2 | off |
| 2 | `global-l2-basis` | global | L2 | 50 ms |
| 3 | `global-l1` | global | L1 | off |
| 4 | `global-l1-basis` | global | L1 | 50 ms |
| 5 | `ss-l2` | selective | L2 | off |
| 6 | `ss-l2-basis` | selective | L2 | 50 ms |
| 7 | `ss-l1` | selective | L1 | off |
| 8 | `ss-l1-basis` | selective | L1 | 50 ms |
| 9 | `unfreeze-l2` | selective + unfreeze | L2 | off |
| 10 | `unfreeze-l2-basis` | selective + unfreeze | L2 | 50 ms |
| 11 | `unfreeze-l1` | selective + unfreeze | L1 | off |
| 12 | `unfreeze-l1-basis` | selective + unfreeze | L1 | 50 ms |

The reference `global-l2` (`reg_parameters.BASE_NAME`) is default boosting as the plan defines it. What the
design shows:

- **Each setting on its own** (one change from the reference): selective vs global stopping = 5 vs 1; L1 vs
  L2 = 3 vs 1; basis on vs off = 2 vs 1; unfreeze vs no unfreeze = 9 vs 5 (unfreeze needs selective stopping).
- **Each setting averaged over the others** (main effect): every setting is switched on and off with the others
  held the same, for example selective vs global stopping in the pairs 5/1, 6/2, 7/3 and 8/4.
- **Interactions**: whether one setting's effect depends on another, e.g. whether unfreeze helps more with L1.

Analysis: a mixed-effects model per outcome, `outcome ~ stopping * error * basis + (1 | subject)` (main effects
and interactions), a Friedman test with post-hoc comparisons to rank the strategies across simulation cases
(Demšar 2006, JMLR), and an ablation view from the full combination. The summary tables carry the factor
levels of each fit (`stopping`, `error`, `basis` columns) for this; `reg_stats.py` computes the statistics and
both notebooks show them (section "Statistics for the factorial design").

The unfreeze strategies use the `boosting/unfreeze` branch of eelbrain. All strategies are fitted with the same
eelbrain build (environment `cocktail-cortical-unfreeze`), so no difference comes from software versions.

Results go to `derivatives/results_regularization_factorial`; the earlier 13-strategy results (which also
varied step size) stay untouched in `derivatives/results_regularization`.

## 2. Simulated test cases

Semi-synthetic EEG from the real cocktail-party predictors, so the correlation between envelopes and onsets,
between frequency bands, and between the talkers and the mixture is that of real speech. Only the response and
the noise are simulated. Cases span the plan's four axes (change one property of `SIM_BASE` at a time; defined
in `reg_parameters.SIM_SWEEPS` and `SIM_EXTRA_CASES`):

| Axis | Cases | Why |
|---|---|---|
| Noise level | `target_r` 0.05 (base, moderate), 0.02 (heavy), 0.01 (extreme) | how each strategy degrades |
| Model complexity | `model` envelope-1, attended-8, two-talker (base), overt-masked | selective stopping / unfreeze with more predictors |
| TRF shape | `kernel` sharp, cortical (base), broad, mixed | basis functions help or hurt by response profile |
| Noise distribution | `noise` pink (base), heavy-tailed | L1 vs L2 |
| Predictor structure | `null=correlated`, `null=unrelated`, `dominant=correlated`, `dominant=unrelated` | when unfreeze recovers suppressed predictors |

Each case generates `n_subjects` simulated subjects sharing one ground-truth TRF with independent noise,
topography and small latency/amplitude jitter.

## 3. Real-data test cases

A binaural cocktail-party EEG dataset, 13 subjects. Reduced for now to the **three most complex model
configurations** from the plan's five (simpler ones can be added back later):

- `diotic` with `FULL_BASE` — attended + ignored + mixture envelopes and onsets.
- `dichotic` with `FULL_BASE` — same model, ear-specific channels.
- `diotic-overt-masked` with `FULL_MASKED` — overt vs. masked onsets, most complex.

Defined in `reg_parameters.REAL_CASES`.

## 4. Outcome measures

### Simulations (`run_simulations.measures`), ground truth known:

- **TRF recovery**: `trf_r` (correlation of the estimated with the true TRFs), `trf_r_time` (same on the
  band-summed time course), `trf_r_per_predictor`, `gain` (amplitude along the true TRF), `latency_error`.
- **Prediction accuracy**: held-out `r` and `ev` (explained variance).
- **Error**: `rel_error` = |estimate − truth| / |truth|.
- **Spurious weights**: `null_share` (energy on predictors with no true response).
- **Sparsity**: fraction of weights left at zero.
- **Cost**: fit time.

### Real data (`run_real.py`, `summarize.py`), ground truth unknown:

- **Prediction accuracy**: held-out `r` and `ev` in the ROI and over all sensors.
- **TRF reliability**: split-half correlation of the group TRFs across 200 random subject splits.
- **TRF interpretability** (qualitative): expected auditory components, plausible latencies, scalp topographies.
- **Convergence check**: do the strategies that recover TRFs best in simulations also give the most reliable
  and plausible TRFs in the real data?
- The main analysis's predictor tests repeated with every strategy, to see whether the scientific conclusions
  depend on the strategy.

Every strategy is fitted to the **same** data (same simulated subjects, same real subjects), so comparisons are
paired over subjects. All measures use the held-out test partition that no fitting or stopping decision sees.

## 5. Expected findings (from the plan)

1. Selective stopping should help complex models more than simple ones (per-predictor stopping keeps strong
   predictors from dictating the global stopping point).
2. The basis function should trade temporal resolution for stability: better TRF recovery in noisy conditions,
   but blurring of sharp onset peaks at high SNR.
3. Unfreeze should recover predictors that selective stopping silences too early, particularly with correlated
   predictors or predictors that differ in strength.
4. L1 should produce sparser TRFs; this may help when the true response is concentrated but hurt when broad.
5. No single strategy should dominate across all conditions, making the practical contribution a
   condition-dependent recommendation.

## 6. Phases

| Phase | What | Status |
|---|---|---|
| 0 | Pilot: `unfreeze` on the cocktail data (`analysis/unfreeze_test.py`) | done |
| 1 | Simulations: all 12 strategies × all simulation cases | ready to run (`01_simulations.ipynb`) |
| 2 | Real cocktail data: all strategies × the 3 real cases, with the predictor tests | ready to run (`02_real_data.ipynb`) |
| 3 | Add back the simpler real-data cases (envelope-only, diotic env+onsets) | after 1–2 |
| 4 | Interactions: the strategies that matter in phases 1–2, crossed with the properties that matter | after 1–2 |
| 5 | Write-up | |

## 7. Known limits

- **Identifiability**: envelopes and onsets of the same talker are correlated, as are neighbouring frequency
  bands, so different TRFs can predict almost equally well. TRF recovery stays below 1 even at very high SNR.
- **Noise**: pink and heavy-tailed noise, not real EEG. A planned addition is real EEG as noise.
- **Single source**: the simulated response has one topography; real responses have several.

## 8. Running it

From VS Code on the Mac, as with the notebooks in `analysis/`. Everything is computed and kept on the cluster;
the Mac only sends commands over SSH and reads summary files into memory.

1. `bash cluster/connect.sh` in a Mac terminal (one Duo login, stays open 12 hours).
2. Commit and push your changes. The cluster runs the code on GitHub's `main`; the notebooks refuse to submit
   while this computer has unpushed changes.
3. `00_setup.ipynb`: updates the cluster's copy of the repo, builds the environment the first time, makes the
   dataset copy, checks everything on the login node, and shows progress and logs.
4. `01_simulations.ipynb` (phase 1) and `02_real_data.ipynb` (phase 2): Run All. The first cell finds what is
   missing on the cluster, submits the jobs, waits (printing their state), and continues with the results. If
   the jobs hit their time limit it submits again and resumes where they stopped (each fit is saved as it
   finishes).

The jobs take hours (simulations) to a few days (real data). The same functions work from a terminal:

```
python regularization/reg_results.py check
python regularization/reg_results.py run simulations    # or: run real   (add --no-wait to submit and return)
python regularization/reg_results.py status
python regularization/reg_results.py log [JOB]
```

Results (on the cluster only): `dataset/cocktail/bids_unfreeze/derivatives/results_regularization_factorial/`
- `simulations/<case>/<strategy>/sub-XX.pickle`, `simulations_summary.pickle`
- `real/<case>/<strategy>/sub-XX.pickle`, `real_tests/...`, `real_summary.pickle`

## 9. Files

| File | Role |
|---|---|
| `reg_parameters.py` | every setting: strategies, test cases, measures' settings, paths |
| `simulate.py` | simulated EEG from the cocktail predictors and known TRFs |
| `run_simulations.py` | fits every strategy to every simulated case and subject; outcome measures |
| `run_real.py` | fits every strategy to the real cocktail EEG; predictor tests |
| `summarize.py` | one summary per stage, with paired comparisons against the reference `global-l2` |
| `reg_stats.py` | statistics for the factorial design, used by both notebooks: each setting on its own, the mixed-effects model, the Friedman test |
| `reg_results.py` | runs the study on the cluster from the notebooks (check, submit, wait, resume) |
| `00_setup.ipynb`, `01_simulations.ipynb`, `02_real_data.ipynb` | setup; phase 1; phase 2 |
| `analysis_paths.py` | where the study reads and writes on the cluster |
| `cluster/` | Slurm jobs and `launch.sh` |

It reuses the main analysis's pipeline and predictor definitions (`analysis/experiment.py`,
`analysis/parameters.py`), design tables, the side-experiment dataset copy, and the same environment. The main
analysis is only imported, never changed.
