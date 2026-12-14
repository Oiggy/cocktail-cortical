"""Collect the saved fits into one table per stage, with each strategy compared with the reference strategy (P.BASE_NAME) on the same data
(paired over subjects). Run on the cluster after the fits (regularization/cluster/ submits it after them); the notebooks
read only the summary files.

    python regularization/summarize.py simulations
    python regularization/summarize.py real
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P
from analysis_paths import dataset_copy

SIM_MEASURES = ['r', 'ev', 'trf_r', 'gain', 'rel_error', 'null_share', 'trf_r_time', 'gain_time', 'latency_error', 'seconds']
REAL_MEASURES = ['r_roi', 'ev_roi', 'r_all', 'ev_all', 'seconds']


def collect(folder: Path, measures: list[str]) -> pd.DataFrame:
    """One row per fit: case, strategy, the strategy's factor levels (stopping, error, basis: for the factorial
    analysis), subject and the measures"""
    rows = []
    for path in sorted(folder.glob('*/*/sub-*.pickle')):
        result = pickle.loads(path.read_bytes())
        rows.append({'case': result['case'], 'strategy': result['strategy'],
                     **P.STRATEGY_FACTORS.get(result['strategy'], {}), 'subject': result['subject'],
                     **{m: result[m] for m in measures if m in result}})
    return pd.DataFrame(rows)


def compare(fits: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Per case and strategy: mean and SEM of each measure, and the paired difference from the reference strategy (P.BASE_NAME) on the
    same subjects (t-test, two-sided)."""
    rows = []
    for case, by_case in fits.groupby('case'):
        base = by_case[by_case.strategy == P.BASE_NAME].set_index('subject')
        for strategy, by_strategy in by_case.groupby('strategy'):
            this = by_strategy.set_index('subject')
            row = {'case': case, 'strategy': strategy, 'n': len(this)}
            for m in measures:
                if m not in this:
                    continue
                row[m] = this[m].mean()
                row[f'{m}_sem'] = this[m].sem()
                common = this.index.intersection(base.index)
                if strategy != P.BASE_NAME and len(common) > 2:
                    diff = this.loc[common, m] - base.loc[common, m]
                    row[f'{m}_diff'] = diff.mean()
                    row[f'{m}_p'] = stats.ttest_1samp(diff, 0).pvalue if diff.std() > 0 else np.nan
            rows.append(row)
    order = {s: i for i, s in enumerate(P.STRATEGIES)}
    out = pd.DataFrame(rows)
    return out.sort_values(['case', 'strategy'], key=lambda c: c.map(order) if c.name == 'strategy' else c)


def reliability(folder: Path) -> pd.DataFrame:
    """Split-half reliability of the group TRFs (real data): the subjects split at random into two halves, the
    correlation of the two halves' mean ROI TRF, averaged over REAL_SPLIT_HALVES splits; per case, strategy and
    predictor. Higher = a TRF shape that depends less on which subjects are included."""
    rng = np.random.default_rng(0)
    rows = []
    for strategy_dir in sorted(folder.glob('*/*')):
        results = [pickle.loads(p.read_bytes()) for p in sorted(strategy_dir.glob('sub-*.pickle'))]
        if len(results) < 4:
            continue
        for x in results[0]['trf_roi']:
            trfs = np.stack([r['trf_roi'][x].ravel() for r in results])
            rs = []
            for _ in range(P.REAL_SPLIT_HALVES):
                order = rng.permutation(len(trfs))
                half = len(trfs) // 2
                a, b = trfs[order[:half]].mean(0), trfs[order[half:]].mean(0)
                rs.append(np.corrcoef(a, b)[0, 1])
            rows.append({'case': results[0]['case'], 'strategy': results[0]['strategy'], 'predictor': x,
                         'split_half_r': float(np.nanmean(rs))})
    return pd.DataFrame(rows)


def tests(folder: Path) -> pd.DataFrame:
    "The predictor tests repeated with each strategy (run_real.py --tests)"
    rows = []
    for path in sorted(folder.glob('*/*/*.pickle')):
        result = pickle.loads(path.read_bytes())
        rows.append({k: result[k] for k in ('case', 'strategy', 'test', 't_max', 'p', 'roi_diff_mean')})
    return pd.DataFrame(rows)


def main(stage: str, folder: Path | None = None) -> None:
    measures = SIM_MEASURES if stage == 'simulations' else REAL_MEASURES
    folder = folder or dataset_copy() / 'derivatives' / P.RESULTS_FOLDER / stage
    fits = collect(folder, measures)
    if fits.empty:
        sys.exit(f"No fits in {folder}")
    out = {'fits': fits, 'summary': compare(fits, measures)}
    if stage == 'real':
        out['reliability'] = reliability(folder)
        out['tests'] = tests(folder.parent / 'real_tests')
    path = folder.parent / f'{stage}_summary.pickle'
    path.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"{len(fits)} fits, {fits.case.nunique()} cases, {fits.strategy.nunique()} strategies -> {path}")


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None)
