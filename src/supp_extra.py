"""Supplementary completeness tables requested by the reviewer:
(a) all 52 message-length comparisons (4 measures x 13 modes), unadjusted and model-adjusted;
(b) the 21 pairwise framework comparisons of failure burden (pooled, confounded, descriptive)."""
import numpy as np, pandas as pd, itertools, warnings
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf
from common import *
warnings.filterwarnings('ignore')
R = Results(); os.makedirs(f'{OUT}/latex_tables', exist_ok=True)
mg = pd.read_pickle(f'{OUT}/metagpt_feat.pkl')
def w(m): return [len(x['text'].split()) for x in m if x['sender'] != 'Human']
mg['m_total'] = mg.msgs.apply(lambda m: sum(w(m))); mg['m_mean'] = mg.msgs.apply(lambda m: np.mean(w(m)))
mg['m_max'] = mg.msgs.apply(lambda m: max(w(m))); mg['m_min'] = mg.msgs.apply(lambda m: min(w(m)))
L13 = [l for l in LABELS if mg['y'+l].sum() > 0]
names = {'m_total': 'Total words', 'm_mean': 'Mean words per message', 'm_max': 'Longest message', 'm_min': 'Shortest message'}
rows = []
groups = pd.factorize(mg.task_id)[0]
for meas in names:
    mg['lx'] = np.log2(mg[meas].clip(lower=1))
    for l in L13:
        y = mg['y'+l]
        a, b = mg.loc[y == 1, meas], mg.loc[y == 0, meas]
        mw = stats.mannwhitneyu(a, b); rbc = 2*mw.statistic/(len(a)*len(b)) - 1
        fit = smf.glm(f'Q("y{l}") ~ lx + C(llm)', data=mg, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': groups})
        ci = fit.conf_int().loc['lx']
        rows.append({'measure': names[meas], 'label': l, 'n_pos': int(y.sum()), 'median_pos': a.median(), 'median_neg': b.median(),
                     'rbc': rbc, 'mw_p': mw.pvalue, 'adj_or': np.exp(fit.params['lx']), 'adj_lo': np.exp(ci[0]), 'adj_hi': np.exp(ci[1]), 'adj_p': fit.pvalues['lx']})
t = pd.DataFrame(rows); t['mw_q'] = bh(t.mw_p); t['adj_q'] = bh(t.adj_p)
t.to_csv(f'{OUT}/T_length_all52.csv', index=False)
R.set('len52_sig_unadj', int((t.mw_q < .05).sum())); R.set('len52_sig_adj', int((t.adj_q < .05).sum()))
print('52 comparisons: sig unadjusted', (t.mw_q < .05).sum(), 'adjusted', (t.adj_q < .05).sum())
dd = dedup(labelled(load())); dd['burden'] = dd[Y].sum(axis=1)
pr = []
for a, b in itertools.combinations(FW_ORDER, 2):
    x, y = dd[dd.mas == a].burden, dd[dd.mas == b].burden
    m = stats.mannwhitneyu(x, y)
    pr.append({'a': a, 'b': b, 'mean_a': x.mean(), 'mean_b': y.mean(), 'rbc': 2*m.statistic/(len(x)*len(y)) - 1, 'p': m.pvalue})
pr = pd.DataFrame(pr); pr['q'] = bh(pr.p); pr.to_csv(f'{OUT}/T_framework_pairs_burden.csv', index=False)
R.set('fwpairs_sig', int((pr.q < .05).sum())); print('framework pairs sig', (pr.q < .05).sum(), 'of', len(pr))
R.save()
def f(v, d=2): return f'{v:.{d}f}'
def q(v): return '$<$0.001' if v < .001 else f'{v:.3f}'
open(f'{OUT}/latex_tables/stab_length_all52.tex', 'w').write(''.join(
    f'{r.measure} & {r.label} & {r.n_pos} & {r.median_pos:,.0f} & {r.median_neg:,.0f} & {f(r.rbc)} & {q(r.mw_q)} & {f(r.adj_or)} [{f(r.adj_lo)}, {f(r.adj_hi)}] & {q(r.adj_q)} \\\\\n' for _, r in t.iterrows()))
open(f'{OUT}/latex_tables/stab_framework_pairs.tex', 'w').write(''.join(
    f'{r.a} & {r.b} & {f(r.mean_a)} & {f(r.mean_b)} & {f(r.rbc)} & {q(r.q)} \\\\\n' for _, r in pr.iterrows()))
