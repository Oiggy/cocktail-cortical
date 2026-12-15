"""Statistics for the factorial design of the regularization study (reg_parameters.STRATEGIES: stopping x error x
basis). Used by both notebooks, on the summary tables (summarize.py), so every number is computed the same way.

1. individual_effects: each setting on its own, as one change from the reference strategy (paired over subjects).
2. factorial_tests: a linear mixed-effects model per case and measure,
       measure ~ stopping * error * basis + (1 | subject)
   with sum-to-zero coding, so each main effect is that setting's effect averaged over the other settings, and the
   interaction terms say whether one setting's effect depends on another. Each term is tested with a Wald chi-square
   test; p values are also corrected over cases (Benjamini-Hochberg false discovery rate, per measure and term).
3. friedman: ranks the strategies within each block (simulation cases, or subjects for the real data), Friedman
   test with the Iman-Davenport correction, then the Nemenyi critical difference for all pairs (Demsar 2006, JMLR).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import reg_parameters as P

FACTORS = ('stopping', 'error', 'basis')
# The order of each factor's levels; the first is the reference level
LEVELS = {'stopping': list(P.STOPPING), 'error': list(P.ERROR), 'basis': ['off', 'on']}
# Which direction is better for each measure. 'gain' is scored as distance from 1 (the right amplitude).
HIGHER_BETTER = {'r', 'ev', 'trf_r', 'trf_r_time', 'r_roi', 'ev_roi', 'r_all', 'ev_all'}
LOWER_BETTER = {'rel_error', 'null_share', 'latency_error', 'gain_error', 'seconds'}
# The one-change comparisons that show each setting on its own: (setting, strategy, compared with)
INDIVIDUAL = [
    ('selective vs global stopping', 'ss-l2', 'global-l2'),
    ('unfreeze vs selective stopping', 'unfreeze-l2', 'ss-l2'),
    ('L1 vs L2 error', 'global-l1', 'global-l2'),
    ('basis on vs off', 'global-l2-basis', 'global-l2'),
]


def prepare(fits: pd.DataFrame) -> pd.DataFrame:
    "Add the factor columns (if the summary predates them) and gain_error = |gain - 1|"
    fits = fits[fits.strategy.isin(P.STRATEGIES)].copy()
    for factor in FACTORS:
        if factor not in fits:
            fits[factor] = fits.strategy.map(lambda s: P.STRATEGY_FACTORS[s][factor])
        fits[factor] = pd.Categorical(fits[factor], categories=LEVELS[factor])
    if 'gain' in fits:
        fits['gain_error'] = (fits['gain'] - 1).abs()
    return fits


def _paired(a: pd.Series, b: pd.Series) -> dict:
    common = a.index.intersection(b.index)
    diff = (a.loc[common] - b.loc[common]).dropna()
    if len(diff) < 3 or diff.std() == 0:
        return {'diff': diff.mean() if len(diff) else np.nan, 'p': np.nan, 'n': len(diff)}
    return {'diff': diff.mean(), 'p': stats.ttest_1samp(diff, 0).pvalue, 'n': len(diff)}


def individual_effects(fits: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Each setting on its own: the mean paired difference (strategy minus the one it is compared with, same
    subjects) and a paired t-test, per case and measure."""
    fits = prepare(fits)
    rows = []
    for case, by_case in fits.groupby('case', observed=True):
        by = {s: d.set_index('subject') for s, d in by_case.groupby('strategy', observed=True)}
        for setting, strategy, reference in INDIVIDUAL:
            if strategy not in by or reference not in by:
                continue
            for m in measures:
                if m in by[strategy]:
                    rows.append({'case': case, 'setting': setting, 'comparison': f'{strategy} - {reference}',
                                 'measure': m, **_paired(by[strategy][m], by[reference][m])})
    return pd.DataFrame(rows)


def _fdr(p: pd.Series) -> pd.Series:
    "Benjamini-Hochberg adjusted p values (NaN kept)"
    out = pd.Series(np.nan, index=p.index)
    ok = p.dropna()
    if len(ok):
        out[ok.index] = stats.false_discovery_control(ok.values, method='bh')
    return out


def _term_name(term: str) -> str:
    "'C(stopping, Sum):C(error, Sum)' -> 'stopping x error'"
    return ' x '.join(part.split('(')[1].split(',')[0] for part in term.split(':'))


def mixed_model(data: pd.DataFrame, measure: str):
    """Fit measure ~ stopping * error * basis + (1 | subject) with sum-to-zero coding. Returns the statsmodels
    result, or None if it cannot be fitted."""
    import statsmodels.formula.api as smf
    data = data.dropna(subset=[measure])
    if data[measure].std() == 0 or data.subject.nunique() < 3:
        return None
    formula = f'{measure} ~ C(stopping, Sum) * C(error, Sum) * C(basis, Sum)'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # convergence warnings are reported in the 'converged' column instead
        model = smf.mixedlm(formula, data, groups=data['subject'].astype(str))
        for method in (None, 'powell'):  # None: statsmodels' default optimizer
            try:
                return model.fit(reml=True, method=method) if method else model.fit(reml=True)
            except (np.linalg.LinAlgError, ValueError):
                continue
        return None  # e.g. not every strategy fitted yet


def factorial_tests(fits: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """The mixed-effects model per case and measure: one row per model term (stopping, error, basis and their
    interactions) with the Wald chi-square, degrees of freedom, p and the false-discovery-rate-corrected p
    (over cases, per measure and term)."""
    fits = prepare(fits)
    rows = []
    for case, by_case in fits.groupby('case', observed=True):
        for m in measures:
            if m not in by_case:
                continue
            result = mixed_model(by_case, m)
            if result is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                wald = result.wald_test_terms(skip_single=False, scalar=True).summary_frame()
            for term, row in wald.iterrows():
                if term == 'Intercept':
                    continue
                rows.append({'case': case, 'measure': m, 'term': _term_name(term), 'chi2': row['chi2'],
                             'df': int(row['df constraint']), 'p': row['P>chi2'], 'converged': result.converged})
    out = pd.DataFrame(rows, columns=['case', 'measure', 'term', 'chi2', 'df', 'p', 'converged'])
    out['p_fdr'] = out.groupby(['measure', 'term'], group_keys=False)['p'].apply(_fdr) if len(out) else []
    return out


def level_means(fits: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """The size of each main effect: the mean of each setting's levels, averaged over the other settings (each
    strategy weighs the same), per case and measure."""
    fits = prepare(fits)
    per_strategy = fits.groupby(['case', 'strategy', *FACTORS], observed=True)[measures].mean().reset_index()
    rows = []
    for factor in FACTORS:
        means = per_strategy.groupby(['case', factor], observed=True)[measures].mean().reset_index()
        means = means.rename(columns={factor: 'level'})
        means.insert(1, 'factor', factor)
        rows.append(means)
    return pd.concat(rows, ignore_index=True)


def friedman(table: pd.DataFrame, higher_better: bool, alpha: float = 0.05) -> dict:
    """Friedman test over a blocks x strategies table (rows: simulation cases or subjects; columns: strategies),
    as Demsar (2006, JMLR) recommends: rank the strategies within each block (1 = best), test whether the mean
    ranks differ (Friedman chi-square and the Iman-Davenport F), then the Nemenyi critical difference: two
    strategies whose mean ranks differ by more than it are significantly different."""
    table = table.dropna()
    n, k = table.shape
    ranks = (-table if higher_better else table).rank(axis=1, method='average')
    mean_ranks = ranks.mean().sort_values()
    chi2, p = stats.friedmanchisquare(*[table[c].values for c in table])
    f = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) != chi2 else np.inf
    p_f = stats.f.sf(f, k - 1, (k - 1) * (n - 1))
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    names = list(mean_ranks.index)
    pairs = [(a, b, mean_ranks[b] - mean_ranks[a]) for i, a in enumerate(names) for b in names[i + 1:]]
    different = pd.DataFrame([(a, b, d) for a, b, d in pairs if d > cd], columns=['better', 'worse', 'rank_difference'])
    return {'n_blocks': n, 'k': k, 'chi2': chi2, 'p': p, 'iman_davenport_F': f, 'p_F': p_f, 'cd': cd,
            'mean_ranks': mean_ranks, 'different': different}


def friedman_table(fits: pd.DataFrame, measure: str, block: str = 'case') -> pd.DataFrame:
    "blocks x strategies table of the mean measure (block: 'case' or 'subject'), in the order of P.STRATEGIES"
    fits = prepare(fits)
    table = fits.pivot_table(index=block, columns='strategy', values=measure, aggfunc='mean', observed=True)
    return table[[s for s in P.STRATEGIES if s in table.columns]]


def plot_ranks(result: dict, ax, title: str = '') -> None:
    """Mean rank of each strategy (1 = best) with the Nemenyi critical difference: strategies joined by a grey bar
    are not significantly different."""
    ranks = result['mean_ranks']
    colors = {'global': '#888888', 'ss': '#3274a1', 'unfreeze': '#e1812c'}
    y = np.arange(len(ranks))[::-1]
    ax.scatter(ranks.values, y, c=[colors[P.STRATEGY_FACTORS[s]['stopping']] for s in ranks.index], zorder=3)
    ax.set_yticks(y, ranks.index)
    for i, (name, r) in enumerate(ranks.items()):  # the bar: every strategy within cd of this one
        reach = ranks[(ranks >= r) & (ranks - r <= result['cd'])]
        if len(reach) > 1:
            ax.plot([r, reach.max()], [y[i] - 0.25] * 2, color='grey', alpha=0.5, linewidth=2)
    ax.set_xlabel('mean rank (1 = best)')
    ax.set_title(f"{title}\nFriedman p = {result['p']:.3g}; critical difference = {result['cd']:.2f}", fontsize=10)
    ax.invert_xaxis()
