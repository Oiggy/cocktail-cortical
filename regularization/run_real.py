"""Fit every boosting strategy (reg_parameters.STRATEGIES) to the real Alice EEG, for each model level
(reg_parameters.LEVELS) and subject. Run by regularization/cluster/reg_real.sbatch.

Each fit uses the same cross-validation as the simulations (reg_parameters.REAL_SPLIT: the 12 segments concatenated,
5 contiguous folds, one held out as the test set), so prediction accuracy is measured on data that no fitting or
stopping decision saw. Each result is saved as soon as it is done; a resubmitted job only does what is missing. A
level whose predictors are not made yet (e.g. the cohort predictors before the phoneme alignment) is skipped.

    python regularization/run_real.py            # the fits
    python regularization/run_real.py --check    # on the login node: the data and predictors load; nothing is fitted

Environment variables: REG_CASES, REG_STRATEGIES, REG_SUBJECTS (space-separated) to do only some.
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import alice
import reg_parameters as P


def log(*args) -> None:
    print(time.strftime('%F %T'), *args, flush=True)


def out_dir() -> Path:
    return alice.results_dir() / 'real'


def result_path(case: str, strategy: str, subject: str) -> Path:
    return out_dir() / case / strategy / f'sub-{subject}.pickle'


def fit(eeg, xs, strategy: str) -> dict:
    "One boosting fit; the measures and TRFs that are kept"
    from eelbrain import boosting
    settings = {**P.BASE_STRATEGY, **P.STRATEGIES[strategy]}
    t0 = time.time()
    res = boosting(eeg, xs, P.TSTART, P.TSTOP, scale_data=True, **settings, **P.REAL_SPLIT)
    seconds = time.time() - t0
    hs = res.h_scaled
    hs = list(hs) if isinstance(hs, tuple) else [hs]
    r, ev = res.r, res.proportion_explained
    trfs = {}
    for x, h in zip(xs, hs):
        dims = ('sensor', 'frequency', 'time') if h.has_dim('frequency') else ('sensor', 'time')
        trfs[x.name] = h.get_data(dims).astype(np.float16)  # full TRF: the ROI is chosen later, in summarize.py
    return {
        'settings': settings, 'seconds': seconds,
        'r_all': float(r.mean()), 'ev_all': float(ev.mean()),
        'r_map': np.asarray(r.get_data('sensor'), np.float32), 'ev_map': np.asarray(ev.get_data('sensor'), np.float32),
        'sensors': list(r.sensor.names), 'trf': trfs, 'trf_time': hs[0].time.times,
    }


def run(cases: list[str], strategies: list[str], subjects: list[str]) -> None:
    for subject in subjects:
        for case in cases:
            todo = [s for s in strategies if not result_path(case, s, subject).exists()]
            if not todo:
                continue
            codes = P.LEVELS[case]
            missing = alice.missing_predictors(codes)
            if missing:
                log(f"{case}: skipped, predictors not made yet: {', '.join(missing)}")
                continue
            eeg, xs = alice.load_subject(subject, codes)
            for strategy in todo:
                log(f"fitting {subject} {case} {strategy}")
                result = {'case': case, 'strategy': strategy, 'subject': subject, 'predictors': codes,
                          'segments': eeg.info.get('segments'), **fit(eeg, xs, strategy)}
                path = result_path(case, strategy, subject)
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + '.part')
                part.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
                part.replace(path)
                log(f"saved {subject} {case} {strategy} ({result['seconds'] / 60:.1f} min, r = {result['r_all']:.4f})")


def main() -> None:
    subjects = os.environ.get('REG_SUBJECTS', ' '.join(alice.subjects())).split()
    cases = os.environ.get('REG_CASES', ' '.join(P.REAL_CASES)).split()
    strategies = os.environ.get('REG_STRATEGIES', ' '.join(P.STRATEGIES)).split()
    log(f"{len(subjects)} subjects; levels {cases}; strategies {strategies}")
    if 'EELBRAIN_N_WORKERS' in os.environ:
        from eelbrain import configure
        configure(n_workers=int(os.environ['EELBRAIN_N_WORKERS']))
    if '--check' in sys.argv:
        alice.check()
        return
    run(cases, strategies, subjects)


if __name__ == '__main__':
    main()
