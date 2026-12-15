"""Fit every boosting strategy (reg_parameters.STRATEGIES) to every simulated test case and subject, and keep the outcome
measures. Run on the cluster by regularization/cluster/reg_simulations.sbatch (one array task per case); each fit is
saved as soon as it is done, so a resubmitted task only does what is missing.

    python regularization/run_simulations.py --case-index 0        # one case (Slurm array task)
    python regularization/run_simulations.py --list                 # the cases and their index
    python regularization/run_simulations.py --generated --out DIR --case base --subjects 2 --strategies global-l2 unfreeze-l2
                                                                      # anywhere, with generated predictors (testing)
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P
import simulate


def cases() -> dict[str, dict]:
    "Every simulated test case: the base case, one change at a time from it, and the extra contrasts"
    out = {'base': dict(P.SIM_BASE)}
    for key, values in P.SIM_SWEEPS.items():
        for value in values:
            out[f'{key}={value}'] = {**P.SIM_BASE, key: value}
    for name, change in P.SIM_EXTRA_CASES.items():
        out[name] = {**P.SIM_BASE, **change}
    return out


def results_dir(root: Path | None) -> Path:
    if root is not None:
        return root
    import alice
    return alice.results_dir() / 'simulations'


def fit(sim: dict, strategy: dict) -> dict:
    "One boosting fit and its outcome measures"
    from eelbrain import boosting
    settings = {**P.BASE_STRATEGY, **strategy}
    t0 = time.time()
    res = boosting(sim['y'], sim['xs'], P.TSTART, P.TSTOP, scale_data=True, **settings, **P.SIM_SPLIT)
    seconds = time.time() - t0
    hs = res.h_scaled
    hs = list(hs) if isinstance(hs, tuple) else [hs]
    # compare on the lags both have, matched by sample (eelbrain's TRF time axis starts at a whole sample and can
    # extend past the true TRF's lags)
    true_samples = np.round(simulate.lags().times * P.FS).astype(int)
    # Both TRFs in units of y per standard deviation of the predictor (per band), so that measures pooled over
    # predictors are not dominated by those with small units (an onset spectrogram, impulses, surprisal in bits)
    est, true = [], []
    for h, h_true, x in zip(hs, sim['h_true'], sim['xs']):
        dims = ('sensor', 'frequency', 'time') if h.has_dim('frequency') else ('sensor', 'time')
        sd = x.get_data(('frequency', 'time') if x.has_dim('frequency') else 'time').std(-1)
        sd = sd[None, :, None] if h.has_dim('frequency') else sd
        e = h.get_data(dims) * sd
        est_samples = np.round(h.time.times * P.FS).astype(int)
        common = np.intersect1d(est_samples, true_samples)
        est.append(e[..., np.searchsorted(est_samples, common)])
        true.append(h_true[..., np.searchsorted(true_samples, common)] * sd)
    return {'settings': settings, 'seconds': seconds, **measures(res, est, true, common / P.FS)}


def measures(res, est: list[np.ndarray], true: list[np.ndarray], times: np.ndarray) -> dict:
    """Outcome measures of one fit (TRFs in units of y per SD of each predictor band, see fit()).
    r, ev: held-out prediction (test partition), mean over sensors.
    trf_r: correlation of the estimated with the true TRFs over the responding predictors.
    gain: amplitude of the estimate along the true TRF (1 = right size, <1 shrunk, >1 inflated).
    rel_error: |estimate - truth| / |truth|, all predictors.
    null_share: share of the estimate's energy on predictors with no true response (spurious weights).
    sparsity: fraction of weights left at zero across all predictors (research plan's sparsity measure).
    trf_r_time, gain_time: as trf_r and gain on the TRFs summed over frequency bands (the time course usually
    interpreted), which neighbouring bands' correlation does not blur.
    latency_error: |latency of the estimated - the true largest peak| (s), on the time course averaged over sensors
    and bands, searched within 50 ms of the true peak; mean over responding predictors."""
    responding = [i for i, t in enumerate(true) if np.any(t)]
    null = [i for i, t in enumerate(true) if not np.any(t)]
    e_resp = np.concatenate([est[i].ravel() for i in responding])
    t_resp = np.concatenate([true[i].ravel() for i in responding])
    e_all = np.concatenate([e.ravel() for e in est])
    t_all = np.concatenate([t.ravel() for t in true])
    energy = np.sum(e_all ** 2)
    null_energy = sum(np.sum(est[i] ** 2) for i in null)
    e_time = np.concatenate([(est[i].sum(1) if est[i].ndim == 3 else est[i]).ravel() for i in responding])
    t_time = np.concatenate([(true[i].sum(1) if true[i].ndim == 3 else true[i]).ravel() for i in responding])
    latency_errors = []
    for i in responding:
        e_tc = est[i].mean(0).sum(0) if est[i].ndim == 3 else est[i].mean(0)
        t_tc = true[i].mean(0).sum(0) if true[i].ndim == 3 else true[i].mean(0)
        peak = np.argmax(np.abs(t_tc))
        window = np.abs(times - times[peak]) <= 0.050
        signed = e_tc * np.sign(t_tc[peak])  # the estimated peak of the same polarity
        latency_errors.append(abs(times[window][np.argmax(signed[window])] - times[peak]))
    return {
        'latency_error': float(np.mean(latency_errors)),
        'r': float(np.mean(res.r.x)),
        'ev': float(np.mean(res.proportion_explained.x)),
        'trf_r': float(np.corrcoef(e_resp, t_resp)[0, 1]) if np.any(e_resp) else 0.0,
        'gain': float(e_resp @ t_resp / (t_resp @ t_resp)),
        'rel_error': float(np.linalg.norm(e_all - t_all) / np.linalg.norm(t_all)),
        'null_share': float(null_energy / energy) if energy > 0 else 0.0,
        'sparsity': float(np.mean(np.abs(e_all) < 1e-12)),
        'trf_r_time': float(np.corrcoef(e_time, t_time)[0, 1]) if np.any(e_time) else 0.0,
        'gain_time': float(e_time @ t_time / (t_time @ t_time)),
        'trf_r_per_predictor': [float(np.corrcoef(e.ravel(), t.ravel())[0, 1]) if np.any(t) and np.any(e) else np.nan
                                for e, t in zip(est, true)],
    }


def run_case(name: str, case: dict, out: Path, strategies: list[str], n_subjects: int, generated: bool) -> None:
    for subject in range(1, n_subjects + 1):
        sim = None
        for strategy in strategies:
            path = out / name / strategy / f'sub-{subject:02d}.pickle'
            if path.exists():
                continue
            if sim is None:  # the same simulated data for every strategy
                sim = simulate.simulate_subject(case, subject, generated)
            result = {'case': name, 'case_settings': case, 'strategy': strategy, 'subject': subject,
                      'predictors': sim['codes'],
                      **fit(sim, P.STRATEGIES[strategy])}
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + '.part')
            part.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
            part.replace(path)
            print(f"{time.strftime('%F %T')} {name} {strategy} sub-{subject:02d}: r={result['r']:.4f} "
                  f"ev={result['ev']:.5f} trf_r={result['trf_r']:.3f} gain={result['gain']:.2f} "
                  f"({result['seconds']:.0f} s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--case-index', type=int)
    parser.add_argument('--case', nargs='*')
    parser.add_argument('--strategies', nargs='*', default=list(P.STRATEGIES))
    parser.add_argument('--subjects', type=int)
    parser.add_argument('--generated', action='store_true', help='generated predictors instead of the Alice ones')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    all_cases = cases()
    if args.list:
        for i, name in enumerate(all_cases):
            print(i, name)
        return
    if args.case_index is not None:
        names = [list(all_cases)[args.case_index]]
    else:
        names = args.case or list(all_cases)
    out = results_dir(args.out)
    for name in names:
        case = all_cases[name]
        run_case(name, case, out, args.strategies, args.subjects or case['n_subjects'], args.generated)


if __name__ == '__main__':
    if 'EELBRAIN_N_WORKERS' in os.environ:
        from eelbrain import configure
        configure(n_workers=int(os.environ['EELBRAIN_N_WORKERS']))
    main()
