"""Fit every boosting strategy (reg_parameters.STRATEGIES) to the real cocktail EEG for each real-data test case
(reg_parameters.REAL_CASES), and optionally repeat the predictor tests (REAL_TESTS) with each strategy.

Runs in the side-experiment copy of the dataset (cluster/make_unfreeze_root.sh: preprocessed EEG copied, raw data
and predictors linked) with the cocktail-cortical-unfreeze environment, as analysis/unfreeze_test.py does, so the
main analysis is never written to. Each result is saved as soon as it is done; a resubmitted job only does what is
missing. Run by regularization/cluster/reg_real.sbatch.

    python regularization/run_real.py            # the fits
    python regularization/run_real.py --tests    # the predictor tests (after the fits)
    python regularization/run_real.py --check    # on the login node: the pipeline opens; nothing is fitted
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

os.environ['COCKTAIL_RESULTS'] = 'remote'  # experiment.py then builds no pipeline of its own

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P
from analysis_paths import MAIN_ROOT, dataset_copy, import_analysis

ex, A = import_analysis()


def log(*args) -> None:
    print(time.strftime('%F %T'), *args, flush=True)


def pipeline():
    "The cocktail pipeline in the dataset copy, with one estimator per strategy ('reg-<strategy>')"
    from eelbrain.pipeline import Boosting
    root = dataset_copy()
    if not (root / 'derivatives' / 'mne').is_dir():
        sys.exit(f"{root} is not set up: run cluster/make_unfreeze_root.sh first")
    if root.resolve() == MAIN_ROOT.resolve():
        sys.exit("Refusing to run in the main dataset")
    ex.DATA_ROOT = str(root)  # experiment.py's methods read DATA_ROOT when they run
    estimators = {f'reg-{name}': Boosting(**{**P.BASE_STRATEGY, **change, 'partitions': P.REAL_PARTITIONS})
                  for name, change in P.STRATEGIES.items()}
    cls = type(ex.BinauralCocktail.__name__, (ex.BinauralCocktail,), {'estimators': estimators, '__module__': ex.__name__})
    e = cls(str(root))
    subjects = list(e.iter('subject'))
    # the copied ICA files are the main analysis' own; their record of how they were made is not copied
    for subject in subjects:
        e.load_ica(accept_stale=True, raw=A.PARAMETERS['raw'], subject=subject)
    return e, subjects


def roi() -> list[str]:
    path = MAIN_ROOT / 'derivatives' / 'results' / 'roi.txt'
    if path.exists():
        sensors = [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith('#')]
        if sensors:
            return sensors
    return list(A.ROI_FALLBACK)


def out_dir() -> Path:
    return dataset_copy() / 'derivatives' / P.RESULTS_FOLDER / 'real'


def fit_case(e, subjects: list[str], case: str, strategy: str, sensors: list[str]) -> None:
    folder = out_dir() / case / strategy
    if all((folder / f'sub-{s}.pickle').exists() for s in subjects):
        log(f"{case} {strategy}: done already")
        return
    epoch, model_name = P.REAL_CASES[case]
    model = getattr(A, model_name)
    log(f"fitting {case} {strategy}: {model}")
    t0 = time.time()
    ds = e.load_trfs('all', model, epoch=epoch, estimator=f'reg-{strategy}', **A.PARAMETERS)
    seconds = (time.time() - t0) / len(subjects)
    folder.mkdir(parents=True, exist_ok=True)
    in_roi = [s for s in sensors if s in ds['r'].sensor.names]
    predictors = [x for x in ds.info['xs']]
    for i, subject in enumerate(ds['subject']):
        r, ev = ds['r'][i], ds['ev'][i]
        result = {
            'case': case, 'strategy': strategy, 'subject': str(subject), 'epoch': epoch, 'model': model,
            'settings': {**P.BASE_STRATEGY, **P.STRATEGIES[strategy]}, 'seconds': seconds,
            'r_roi': float(r.sub(sensor=in_roi).mean()), 'ev_roi': float(ev.sub(sensor=in_roi).mean()),
            'r_all': float(r.mean()), 'ev_all': float(ev.mean()),
            'r_map': np.asarray(r.x, np.float32), 'sensors': list(r.sensor.names),
            # ROI-averaged TRF per predictor (frequency x time, or time), for shape and reliability
            'trf_roi': {x: np.asarray(ds[x][i].sub(sensor=in_roi).mean('sensor').x, np.float32) for x in predictors},
            'trf_time': {x: ds[x].time.times for x in predictors[:1]},
        }
        path = folder / f'sub-{subject}.pickle'
        part = path.with_name(path.name + '.part')
        part.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
        part.replace(path)
    log(f"saved {case} {strategy} ({seconds * len(subjects) / 60:.1f} min)")


def test_term(kind: str, role: str) -> str:
    "The predictor name for a REAL_TESTS entry, from analysis/parameters.py's own name functions"
    role_prefix = {'attend': ex.ATTEND, 'ignore': ex.IGNORE, 'mix': ex.MIX}[role]
    return {'envelope': A.envelope, 'onset': A.onset, 'overt': A.overt_onset, 'masked': A.masked_onset}[kind](role_prefix)


def run_tests(e, case: str, strategy: str, sensors: list[str]) -> None:
    epoch, model_name = P.REAL_CASES[case]
    model = getattr(A, model_name)
    for kind, role in P.REAL_TESTS.get(model_name, []):
        path = out_dir().parent / 'real_tests' / case / strategy / f'{kind}-{role}.pickle'
        if path.exists():
            continue
        term = test_term(kind, role)
        log(f"test {case} {strategy}: {term}")
        data, _ = e.load_model_test(f"{model} @ {term}", estimator=f'reg-{strategy}', metric=A.METRIC, pmin=A.PMIN,
                                    epoch=epoch, return_data=True, **A.PARAMETERS)
        in_roi = [s for s in sensors if s in data[A.METRIC].sensor.names]
        res = ex._roi_test(data, A.METRIC, in_roi)
        test = data.sub("model == 'test'")
        baseline = data.sub("model == 'baseline'")
        assert list(test['subject']) == list(baseline['subject'])
        diff = test[A.METRIC].sub(sensor=in_roi).mean('sensor').x - baseline[A.METRIC].sub(sensor=in_roi).mean('sensor').x
        result = {'case': case, 'strategy': strategy, 'test': f'{kind}-{role}', 'term': term,
                  't_max': float(np.nanmax(res.t.x)), 'p': float(np.nanmin(res.p.x)),
                  'roi_diff_mean': float(np.mean(diff)), 'roi_diff': diff.astype(np.float32)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))


def main() -> None:
    e, subjects = pipeline()
    sensors = roi()
    log(f"{len(subjects)} subjects; ROI {len(sensors)} sensors; cases {list(P.REAL_CASES)}; strategies {list(P.STRATEGIES)}")
    if '--check' in sys.argv:
        log("check OK")
        return
    cases = os.environ.get('REG_CASES', ' '.join(P.REAL_CASES)).split()
    strategies = os.environ.get('REG_STRATEGIES', ' '.join(P.STRATEGIES)).split()
    for case in cases:
        for strategy in strategies:
            if '--tests' in sys.argv:
                run_tests(e, case, strategy, sensors)
            else:
                fit_case(e, subjects, case, strategy, sensors)


if __name__ == '__main__':
    main()
