"""Convergence check: do the simulations' strategy ranking and the real Alice EEG's ranking agree?

Compares two things for each real-data model level (envelope, acoustic, cohort, word):
  1. The strategy ranking under the matching simulation case (same model complexity, pink noise).
  2. The strategy ranking under `noise=real` (real Alice EEG as noise, word level only).
against the real-data strategy ranking at that level.

Ranks are computed per subject (1 = best in that subject's block), averaged over subjects. Agreement
is Spearman's rho and Kendall's tau between the mean ranks. Each contrast (ss > global, unfreeze vs
ss, L1 > L2, basis helps) is also checked for sign agreement.

    python regularization/convergence.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reg_parameters as P
import reg_results as R

SIM_CASE_FOR_LEVEL = {
    'envelope': 'model=envelope',
    'acoustic': 'model=acoustic',
    'cohort':   'model=cohort',
    'word':     'base',
}
SIM_MEASURE = 'r'       # prediction correlation on sim test fold (sensor mean)
REAL_MEASURE = 'r_roi'  # prediction correlation on real test fold (ROI mean)


def mean_ranks(fits: pd.DataFrame, measure: str) -> pd.Series:
    """Mean Friedman rank per strategy (1 = best) across subjects, blocked by subject."""
    table = fits.pivot_table(index='subject', columns='strategy', values=measure)
    ranks = (-table).rank(axis=1, method='average')  # higher value = lower rank number = better
    strategies = [s for s in P.STRATEGIES if s in ranks.columns]
    return ranks[strategies].mean().sort_values()


def agreement(a: pd.Series, b: pd.Series) -> dict:
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    return {
        'n_strategies': len(common),
        'spearman_rho': stats.spearmanr(a, b).statistic,
        'spearman_p':   stats.spearmanr(a, b).pvalue,
        'kendall_tau':  stats.kendalltau(a, b).statistic,
        'kendall_p':    stats.kendalltau(a, b).pvalue,
        'top3_overlap': len(set(a.nsmallest(3).index) & set(b.nsmallest(3).index)),
    }


def contrast_signs(real_ranks: pd.Series, sim_ranks: pd.Series) -> pd.DataFrame:
    """For each of the four factorial contrasts, do the sim and real means agree on the direction?
    A lower mean rank is better; we report rank_difference = mean(A-block) - mean(B-block). Negative =
    A is better."""
    def mean_by(ranks, selector):
        picked = [s for s in ranks.index if selector(s)]
        return ranks.loc[picked].mean() if picked else np.nan
    rows = []
    for name, (a_sel, b_sel) in {
        'selective vs global stopping':
            (lambda s: s.startswith('ss-'), lambda s: s.startswith('global-')),
        'unfreeze vs selective stopping':
            (lambda s: s.startswith('unfreeze-'), lambda s: s.startswith('ss-')),
        'L1 vs L2 error':
            (lambda s: '-l1' in s, lambda s: '-l2' in s),
        'basis on vs off':
            (lambda s: s.endswith('-basis'), lambda s: not s.endswith('-basis')),
    }.items():
        d_real = mean_by(real_ranks, a_sel) - mean_by(real_ranks, b_sel)
        d_sim  = mean_by(sim_ranks,  a_sel) - mean_by(sim_ranks,  b_sel)
        rows.append({
            'contrast': name,
            'sim_rank_diff': d_sim, 'real_rank_diff': d_real,
            'sim_direction': 'A better' if d_sim < 0 else 'B better',
            'real_direction': 'A better' if d_real < 0 else 'B better',
            'agree': (d_sim < 0) == (d_real < 0),
        })
    return pd.DataFrame(rows)


def run() -> None:
    sim = R.load_summary('simulations')
    real = R.load_summary('real')
    sim_fits = sim['fits']
    real_fits = real['fits']

    print(f"simulations: {len(sim_fits)} fits across {sim_fits.case.nunique()} cases, "
          f"{sim_fits.strategy.nunique()} strategies, {sim_fits.subject.nunique()} subjects/case")
    print(f"real:        {len(real_fits)} fits across {real_fits.case.nunique()} levels, "
          f"{real_fits.strategy.nunique()} strategies, {real_fits.subject.nunique()} subjects/level")

    # 1. Each real level vs its matching simulation case (pink noise).
    print("\n=== Ranking agreement: real level vs matching simulation case (pink noise) ===")
    agree_rows = []
    rank_tables = {}
    for level, sim_case in SIM_CASE_FOR_LEVEL.items():
        rr = mean_ranks(real_fits[real_fits.case == level], REAL_MEASURE)
        sr = mean_ranks(sim_fits[sim_fits.case == sim_case], SIM_MEASURE)
        rank_tables[level] = pd.DataFrame({'sim_rank': sr, 'real_rank': rr}).sort_values('real_rank')
        agree_rows.append({'level': level, 'sim_case': sim_case, **agreement(sr, rr)})
    print(pd.DataFrame(agree_rows).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    # 2. Real word level vs simulation noise=real (the only sim case using real Alice EEG as noise).
    print("\n=== Ranking agreement: real WORD level vs simulation noise=real (real EEG noise) ===")
    real_word = mean_ranks(real_fits[real_fits.case == 'word'], REAL_MEASURE)
    sim_noise = mean_ranks(sim_fits[sim_fits.case == 'noise=real'], SIM_MEASURE)
    print(pd.DataFrame({'sim_rank (noise=real)': sim_noise, 'real_rank (word)': real_word})
          .sort_values('real_rank (word)').to_string(float_format=lambda v: f'{v:.2f}'))
    print()
    print(pd.Series(agreement(sim_noise, real_word)).to_string())

    # 3. Four factorial contrasts, sign agreement per level.
    print("\n=== Factorial contrasts: sign agreement (rank_diff; negative = first group better) ===")
    for level, sim_case in SIM_CASE_FOR_LEVEL.items():
        rr = mean_ranks(real_fits[real_fits.case == level], REAL_MEASURE)
        sr = mean_ranks(sim_fits[sim_fits.case == sim_case], SIM_MEASURE)
        print(f"\n-- {level} (real) vs {sim_case} (sim) --")
        print(contrast_signs(rr, sr).to_string(index=False, float_format=lambda v: f'{v:.2f}'))

    # 4. Same contrasts for sim noise=real vs real word level.
    print("\n-- word (real) vs noise=real (sim, real EEG noise) --")
    print(contrast_signs(real_word, sim_noise).to_string(index=False, float_format=lambda v: f'{v:.2f}'))


if __name__ == '__main__':
    run()
