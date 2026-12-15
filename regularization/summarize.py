"""Collect the saved fits into one table per stage, with each strategy compared with the reference strategy (P.BASE_NAME) on the same data
(paired over subjects). Run on the cluster after the fits (regularization/cluster/ submits it after them); the notebooks
read only the summary files.

    python regularization/summarize.py simulations
    python regularization/summarize.py real    # Alice EEG: the ROI, ROI measures, TRF reliability, level gains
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
import alice

SIM_MEASURES = ['r', 'ev', 'trf_r', 'gain', 'rel_error', 'null_share', 'trf_r_time', 'gain_time', 'latency_error', 'seconds']
REAL_MEASURES = ['r_roi', 'ev_roi', 'r_all', 'ev_all', 'seconds']  # r_roi, ev_roi: added by real_roi()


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


def real_roi(folder: Path) -> list[str]:
    """The ROI (reg_parameters.ROI_LEVEL, ROI_FRACTION): the sensors with the highest group-mean prediction accuracy
    at the ROI level, averaged over all strategies equally, so the ROI favours no strategy. If that level has no fits
    yet, the lowest level that has them."""
    cases = [c for c in P.REAL_CASES if any((folder / c).glob('*/sub-*.pickle'))]
    case = P.ROI_LEVEL if P.ROI_LEVEL in cases else cases[0]
    per_strategy = []
    sensors = None
    for strategy_dir in sorted((folder / case).glob('*')):
        maps = []
        for path in sorted(strategy_dir.glob('sub-*.pickle')):
            result = pickle.loads(path.read_bytes())
            sensors = sensors or result['sensors']
            maps.append(result['r_map'])
        if maps:
            per_strategy.append(np.mean(maps, axis=0))
    mean = np.mean(per_strategy, axis=0)
    n = max(1, int(round(len(mean) * P.ROI_FRACTION)))
    return [sensors[i] for i in np.argsort(mean)[::-1][:n]]


def real_fits(folder: Path, roi: list[str]) -> tuple[pd.DataFrame, dict]:
    """One row per real-data fit (as collect(), plus r_roi and ev_roi in the ROI), and the ROI-mean TRF of each fit:
    {(case, strategy): {subject: {predictor: array}}}"""
    rows, trfs = [], {}
    for path in sorted(folder.glob('*/*/sub-*.pickle')):
        r = pickle.loads(path.read_bytes())
        index = [r['sensors'].index(s) for s in roi]
        rows.append({'case': r['case'], 'strategy': r['strategy'], **P.STRATEGY_FACTORS.get(r['strategy'], {}),
                     'subject': r['subject'], 'r_roi': float(r['r_map'][index].mean()),
                     'ev_roi': float(r['ev_map'][index].mean()), 'r_all': r['r_all'], 'ev_all': r['ev_all'],
                     'seconds': r['seconds']})
        trfs.setdefault((r['case'], r['strategy']), {})[r['subject']] = {
            x: h[index].astype(np.float32).mean(0) for x, h in r['trf'].items()}
    return pd.DataFrame(rows), trfs


def reliability(trfs: dict) -> pd.DataFrame:
    """Split-half reliability of the group TRFs (real data): the subjects split at random into two halves, the
    correlation of the two halves' mean ROI TRF, averaged over REAL_SPLIT_HALVES splits; per case, strategy and
    predictor. Higher = a TRF shape that depends less on which subjects are included."""
    rng = np.random.default_rng(0)
    rows = []
    for (case, strategy), by_subject in sorted(trfs.items()):
        if len(by_subject) < 4:
            continue
        subjects = sorted(by_subject)
        for x in by_subject[subjects[0]]:
            data = np.stack([by_subject[s][x].ravel() for s in subjects])
            rs = []
            for _ in range(P.REAL_SPLIT_HALVES):
                order = rng.permutation(len(data))
                half = len(data) // 2
                a, b = data[order[:half]].mean(0), data[order[half:]].mean(0)
                rs.append(np.corrcoef(a, b)[0, 1])
            rows.append({'case': case, 'strategy': strategy, 'predictor': x, 'split_half_r': float(np.nanmean(rs))})
    return pd.DataFrame(rows)


def level_gains(fits: pd.DataFrame, measure: str = 'r_roi') -> pd.DataFrame:
    """Does each model level predict better than the level below it, and does the answer depend on the strategy?
    Per strategy and level: the mean paired difference (this level minus the one below, same subjects) and a paired
    t-test. This is the study's scientific conclusion about the predictors, repeated with every strategy."""
    rows = []
    levels = [c for c in P.REAL_CASES if c in set(fits.case)]
    for strategy, by_strategy in fits.groupby('strategy'):
        table = by_strategy.pivot(index='subject', columns='case', values=measure)
        for below, level in zip(levels, levels[1:]):
            diff = (table[level] - table[below]).dropna()
            p = stats.ttest_1samp(diff, 0).pvalue if len(diff) > 2 and diff.std() > 0 else np.nan
            rows.append({'strategy': strategy, 'level': level, 'compared_with': below, 'measure': measure,
                         'diff': diff.mean(), 'p': p, 'n': len(diff)})
    return pd.DataFrame(rows)


def main(stage: str, folder: Path | None = None) -> None:
    measures = SIM_MEASURES if stage == 'simulations' else REAL_MEASURES
    folder = folder or alice.results_dir() / stage
    if not any(folder.glob('*/*/sub-*.pickle')):
        sys.exit(f"No fits in {folder}")
    if stage == 'real':
        roi = real_roi(folder)
        fits, trfs = real_fits(folder, roi)
        out = {'fits': fits, 'summary': compare(fits, measures), 'roi': roi, 'reliability': reliability(trfs),
               'levels': pd.concat([level_gains(fits, m) for m in ('r_roi', 'ev_roi')], ignore_index=True)}
    else:
        fits = collect(folder, measures)
        out = {'fits': fits, 'summary': compare(fits, measures)}
    path = folder.parent / f'{stage}_summary.pickle'
    path.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"{len(fits)} fits, {fits.case.nunique()} cases, {fits.strategy.nunique()} strategies -> {path}")


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None)
