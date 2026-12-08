# Regularization strategies in the boosting framework for TRF estimation

A study of when each way of regularizing boosting works better or worse, prompted by Christian Brodbeck's suggestion:
*"What are the different conditions under which different regularization strategies might work better or worse? That
would suggest a couple of test cases to build and then compare different regularization strategies' performance."*

Everything runs on the cluster, started from the notebooks in VS Code on the Mac (section 8). Nothing is saved on the Mac.

## 1. Question

Boosting estimates a TRF by many small greedy steps, and is regularized by **how it moves and when it stops**, not by a
penalty term. The question is which of these choices (eelbrain's `boosting` options) give the best TRFs, and under
which properties of the data. The study has two halves:

- **Simulations**: known TRFs, so we can measure how close the estimate is to the truth, not only how well it predicts.
- **Real cocktail EEG**: no ground truth, so we measure prediction, reliability, and whether conclusions change.

Scope is boosting only. Ridge regression is not a strategy here; it can be one reference line in the paper later.

## 2. Strategies (what is varied)

All changes are made one at a time from the main analysis' setting (`base`: 50 ms Hamming basis, L1 error,
delta 0.005, selective stopping 1, no unfreeze). All are fitted with the **same eelbrain build** (the `boosting/unfreeze`
branch), so no difference comes from software versions. Settings: `reg_parameters.STRATEGIES`.

| Family | Strategies | Expected to matter when |
|---|---|---|
| Stopping | `ss0` (all predictors stop together), `ss2`, `ss3` (each stops after 2-3 worse steps), `unfreeze`, `ss2-unfreeze` | null or weak predictors; noisy validation error (low SNR, little data); correlated predictors |
| Smoothness | `basis0`, `basis25`, `basis100` (basis width) | low SNR (wider helps); sharp responses (wider blurs latencies) |
| Error function | `l2` vs L1 | outliers / artifacts in the EEG (L1 should be robust) |
| Step size | `delta2`, `delta10`, `delta-halving` | collinear predictors (small steps commit less greedily); high SNR (finer optimum) |

## 3. Conditions (what makes a strategy win or lose)

Each simulated test case changes **one** property of the data from a base case that resembles a cocktail two-talker
condition (8 min, held-out r about 0.03, two talkers and the mixture, envelopes and onsets in 8 bands).

| Property | Cases | Why |
|---|---|---|
| Signal-to-noise | `target_r` 0.02, 0.05 (base), 0.1, 0.2 | regularization matters most when noise dominates |
| Amount of data | `minutes` 2, 4, 8 (base), 16 | the same, from the data side |
| Number of predictors | `model` envelope-1 (1 channel), attended-8 (16), two-talker (48, base), overt-masked (64) | more parameters, more room to overfit |
| Null predictors | `truth` attend / attend+mix (base) / all; `null=correlated` vs `null=unrelated` | spurious weights; correlated nulls (the ignored talker, the mixture) are the hard case |
| Sparsity across bands | `active_bands` 1, 4, 8 (base) | a response in few bands vs all |
| Response shape | `kernel` sharp, cortical (base), broad | the basis width trades noise for temporal resolution |
| Noise distribution | `noise` pink (base), heavy-tailed | L1 vs L2 |

The simulated predictors are the **real cocktail predictors** (from `dataset/cocktail/bids/derivatives/predictors`), so
the correlation between envelopes and onsets, between frequency bands, and between the talkers and the mixture is that
of real speech. Only the response and the noise are simulated. Settings: `reg_parameters.SIM_*`.

Real-data test cases cover the same axes without ground truth: clean speech (high SNR, few predictors), the diotic,
dichotic and binaural two-talker conditions (lower SNR, correlated predictors), and the overt/masked model (more,
collinear predictors). Settings: `reg_parameters.REAL_CASES`.

## 4. Hypotheses (to be tested, not assumed)

1. Selective stopping beats stopping all together (`ss0`) when the model contains null or weak predictors, by keeping
   their weights near zero (lower `null_share`). It may lose when two correlated predictors both respond, because the
   one that stops first leaves its share to the other.
2. `unfreeze` helps only when the data are informative enough that more steps find signal (high SNR, much data). At
   realistic EEG SNR it inflates the TRFs (`gain` > base, lower `ev`). Pilot: on the cocktail data it lowered
   explained variance in 13/13 subjects in every two-talker condition while r was unchanged (`analysis/unfreeze_test.py`).
3. A wider basis improves TRF recovery at low SNR and for broad responses, at the cost of latency accuracy for sharp
   responses.
4. L1 beats L2 only with heavy-tailed noise.
5. Smaller steps help with collinear predictors (overt/masked model) at the cost of time.

## 5. Outcome measures

Simulations (`run_simulations.measures`):
- **Prediction**: held-out `r` and `ev` (explained variance). Both are needed: the pilot showed they can disagree,
  because `r` ignores the amplitude of the prediction and `ev` does not.
- **TRF recovery**: correlation with the true TRF (`trf_r`, and `trf_r_time` on the band-summed time course).
- **Amplitude bias**: `gain`, the size of the estimate along the true TRF (1 = right size, < 1 shrunk, > 1 inflated).
- **Error**: `rel_error`, |estimate - truth| / |truth|.
- **Spurious weights**: `null_share`, share of the TRF energy on predictors with no true response.
- **Latency**: `latency_error` of the largest peak.
- **Cost**: fit time.

Real data (`run_real.py`, `summarize.py`): held-out `r` and `ev` in the ROI and over all sensors; split-half
reliability of the group TRFs; and the main analysis' predictor tests repeated with every strategy, to see whether the
scientific conclusions depend on the strategy.

Every strategy is fitted to the **same** data (same simulated subjects, same real subjects), so comparisons are paired
over subjects. All measures use the held-out test partition that no fitting or stopping decision sees.

## 6. Phases

| Phase | What | Status |
|---|---|---|
| 0 | Pilot: `unfreeze` on the cocktail data (`analysis/unfreeze_test.py`) | done |
| 1 | Simulations: all strategies x all test cases | ready to run (`01_simulations.ipynb`) |
| 2 | Real cocktail data: all strategies x real test cases, with the predictor tests | ready to run (`02_real_data.ipynb`) |
| 3 | Linguistic, high-dimensional and sparse predictors (word and phoneme onsets) | needs predictors (see below) |
| 4 | Interactions: the strategies that matter in phases 1-2, crossed with the properties that matter | after 1-2 |
| 5 | Write-up | |

**Phase 3 data.** Christian is interested in high-dimensional auditory and linguistic models. The Alice dataset is not on
the cluster or in BIDS yet (its conversion was not finished), so it is not used now. Two routes: (a) word and phoneme
onsets for the cocktail stimuli (an earlier version exists in the `Oiggy/build-trf-predictors` repo, from Whisper
timings with evenly spaced phonemes; these would need forced alignment before use); (b) Alice, once it is converted to
BIDS and on the cluster. Simulated sparse event predictors can be added to `simulate.py` in the meantime.

## 7. Known limits

- **Identifiability**: envelopes and onsets of the same talker are correlated (onsets are the envelope's rises), as
  are neighbouring frequency bands, so different TRFs can predict almost equally well. TRF recovery is therefore below 1
  even at very high SNR (about 0.6 for 8-band envelope + onset models, 0.9 for a single predictor). This is a property of
  speech predictors, and the strategies may differ exactly here.
- **Noise**: pink and heavy-tailed noise, not real EEG. A planned addition is real EEG as noise (EEG recorded during a
  different stimulus, so it has the spectrum and spatial correlation of EEG but no response to the simulated one).
- **Single source**: the simulated response has one topography; real responses have several.

## 8. Running it

From VS Code on the Mac, as with the notebooks in `analysis/`. Everything is computed and kept on the cluster; the Mac
only sends commands over SSH and reads summary files into memory.

1. In a Mac terminal, in the repo root: `bash cluster/connect.sh` (one Duo login, stays open 12 hours).
2. Commit and push your changes (GitHub Desktop). The cluster runs the code on GitHub's `main`; the notebooks refuse to
   submit while this computer has unpushed changes to the code.
3. `00_setup.ipynb`: updates the cluster's copy of the repo, builds the study's environment the first time, makes the
   dataset copy, checks everything on the login node, and shows progress and logs. Submits nothing (except its optional
   last cell, which starts both stages without waiting).
4. `01_simulations.ipynb` (phase 1) and `02_real_data.ipynb` (phase 2): Run All. The first code cell,
   `check_results(stage)`, finds what is missing on the cluster, submits the jobs, waits (printing their state), and then
   the notebook continues with the results. If the jobs hit their time limit it submits again and continues where they
   stopped (each fit is saved as it finishes); if a round saves nothing new it stops and shows the end of the log.

The jobs take hours (simulations) to a few days (real data). The laptop can be closed at any time: the jobs keep running,
the cluster emails when they end, and Run All again picks them up (after `bash cluster/connect.sh` if the connection
closed). The same functions work from a terminal in the repo root:

```
python regularization/reg_results.py check              # set up and check the cluster side
python regularization/reg_results.py run simulations    # or: run real   (add --no-wait to submit and return)
python regularization/reg_results.py status             # progress of both stages and the jobs
python regularization/reg_results.py log [JOB]          # end of the latest (or a given) job log
```

The notebooks also run in the cluster's JupyterHub, from the cluster's copy of the repo (there they use that copy as it
is, without pulling). By hand on a login node: `bash regularization/cluster/launch.sh check|simulations|real|all`.

Results (on the cluster only): `dataset/cocktail/bids_unfreeze/derivatives/results_regularization/`
- `simulations/<case>/<strategy>/sub-XX.pickle`, `simulations_summary.pickle`
- `real/<case>/<strategy>/sub-XX.pickle`, `real_tests/...`, `real_summary.pickle`
- `requests/<stage>.json`: the jobs last submitted for each stage

## 9. Files

| File | Role |
|---|---|
| `reg_parameters.py` | every setting: strategies, test cases, measures' settings, paths |
| `simulate.py` | simulated EEG from the cocktail predictors and known TRFs |
| `run_simulations.py` | fits every strategy to every simulated case and subject; outcome measures |
| `run_real.py` | fits every strategy to the real cocktail EEG; predictor tests |
| `summarize.py` | one summary per stage, with paired comparisons against `base` |
| `reg_results.py` | runs the study on the cluster from the notebooks (check, submit, wait, resume) and reads the results |
| `00_setup.ipynb`, `01_simulations.ipynb`, `02_real_data.ipynb` | setup and progress; phase 1; phase 2 |
| `analysis_paths.py` | where the study reads and writes on the cluster |
| `cluster/` | Slurm jobs and `launch.sh` |

It reuses the rest of the repo: the pipeline and predictor definitions (`analysis/experiment.py`,
`analysis/parameters.py`), the design tables, the side-experiment dataset copy (`cluster/make_unfreeze_root.sh`) and
environment (`cluster/setup_unfreeze_env.sh`). The main analysis is only imported, never changed or written to.
