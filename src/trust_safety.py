"""Behavioural trust and safety indicators.

Trust: each MAST mode is assigned to one of five behavioural trust dimensions, adapted
from the ability-integrity-benevolence model of trust and the predictability dimension of
automation trust. For a configuration, every trace is one piece of evidence per dimension:
positive if no mode of the dimension is annotated, negative otherwise. Evidence is turned
into a subjective-logic opinion (belief, disbelief, uncertainty) with non-informative prior
weight W=2 and base rate 0.5; the expected trust is the Beta(r+1, s+1) mean.
Safety: unbounded communication (termination storms) and verification escape (a non-
verification failure present while verification is also annotated as missing or wrong).
"""
import numpy as np, pandas as pd, itertools
from scipy import stats
from common import *
R = Results()
lab = labelled(load()); dd = dedup(lab)
DIMS = {'Task fidelity': ['1.1', '2.3'], 'Protocol reliability': ['1.3', '1.4', '1.5', '2.1'],
        'Cooperation': ['2.2', '2.4', '2.5'], 'Consistency': ['1.2', '2.6'], 'Verification diligence': ['3.1', '3.2', '3.3']}
def dim_fail(df):
    return pd.DataFrame({d: (df[['y'+l for l in ls]].sum(axis=1) > 0).astype(int) for d, ls in DIMS.items()}, index=df.index)
W = 2.0
def opinion(r, s):
    n = r + s + W
    return {'belief': r/n, 'disbelief': s/n, 'uncertainty': W/n, 'trust': (r+1)/(r+s+2),
            'lo': stats.beta.ppf(.025, r+1, s+1), 'hi': stats.beta.ppf(.975, r+1, s+1)}
F = dim_fail(dd)
rows = []
for (mas, llm, bench), idx in dd.groupby(['mas', 'llm', 'bench']).groups.items():
    for d in DIMS:
        s = int(F.loc[idx, d].sum()); r = len(idx) - s
        rows.append({'mas': mas, 'llm': llm, 'bench': bench, 'n': len(idx), 'dimension': d, 'positive': r, 'negative': s, **opinion(r, s)})
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/T_trust_opinions.csv', index=False)
print(T.pivot_table(index=['mas', 'llm'], columns='dimension', values='trust').round(2))

# Overall trust (all five dimensions clean)
allclean = (F.sum(axis=1) == 0).astype(int)
ov = dd.assign(clean=allclean).groupby(['mas', 'llm', 'bench']).clean.agg(['sum', 'size'])
ov['trust'] = (ov['sum'] + 1) / (ov['size'] + 2); ov.to_csv(f'{OUT}/T_trust_overall.csv')
R.set('trust_overall_range', [float(ov.trust.min()), float(ov.trust.max())])
R.set('trust_overall', {f'{a}|{b}|{c}': float(v) for (a, b, c), v in ov.trust.items()})

# Matched trust contrasts (same task and model): ChatDev vs MetaGPT; MetaGPT model contrasts
def matched_dim(da, db):
    a = da.drop_duplicates('task_id').set_index('task_id'); b = db.drop_duplicates('task_id').set_index('task_id')
    k = a.index.intersection(b.index); return dim_fail(a.loc[k]), dim_fail(b.loc[k])
def mcn(pairs, tag):
    out = []
    for d in DIMS:
        b_ = sum(int(((A[d] == 1) & (B[d] == 0)).sum()) for A, B in pairs); c_ = sum(int(((A[d] == 0) & (B[d] == 1)).sum()) for A, B in pairs)
        n = sum(len(A) for A, _ in pairs); fa = sum(A[d].sum() for A, _ in pairs); fb = sum(B[d].sum() for _, B in pairs)
        out.append({'comparison': tag, 'dimension': d, 'n_pairs': n, 'trust_a': (n - fa + 1)/(n + 2), 'trust_b': (n - fb + 1)/(n + 2),
                    'a_fails_only': b_, 'b_fails_only': c_, 'p': stats.binomtest(b_, b_ + c_).pvalue if b_ + c_ else 1.0})
    o = pd.DataFrame(out); o['q'] = bh(o.p); return o
pairs = [matched_dim(dd[(dd.mas == 'ChatDev') & (dd.llm == l)], dd[(dd.mas == 'MetaGPT') & (dd.llm == l)]) for l in ['GPT-4o', 'Qwen', 'CodeLlama']]
mc = pd.concat([mcn(pairs, 'ChatDev vs MetaGPT'),
                mcn([matched_dim(dd[(dd.mas == 'MetaGPT') & (dd.llm == 'GPT-4o')], dd[(dd.mas == 'MetaGPT') & (dd.llm == 'Claude')])], 'MetaGPT: GPT-4o vs Claude'),
                mcn([matched_dim(dd[(dd.mas == 'MetaGPT') & (dd.llm == 'Qwen')], dd[(dd.mas == 'MetaGPT') & (dd.llm == 'CodeLlama')])], 'MetaGPT: Qwen vs CodeLlama')])
mc.to_csv(f'{OUT}/T_trust_matched.csv', index=False); print(mc.round(3).to_string())
for t, g in mc.groupby('comparison'): R.set(f'trust_matched_sig::{t}', int((g.q < .05).sum()))

# Effect of judge inconsistency on trust: resample one copy per duplicated group
rng = np.random.default_rng(11)
eff = []
for (mas, llm), sub in lab.groupby(['mas', 'llm']):
    grp = [g for _, g in sub.groupby('traj')]
    if not any(len(g) > 1 for g in grp): continue
    draws = []
    for _ in range(2000):
        pick = pd.concat([g.iloc[[rng.integers(len(g))]] for g in grp])
        Fp = dim_fail(pick); draws.append({d: (len(pick) - Fp[d].sum() + 1)/(len(pick) + 2) for d in DIMS})
    D = pd.DataFrame(draws)
    for d in DIMS:
        n = len(grp); base = T[(T.mas == mas) & (T.llm == llm) & (T.dimension == d)].iloc[0]
        eff.append({'mas': mas, 'llm': llm, 'dimension': d, 'n_unique': n, 'label_min': D[d].min(), 'label_max': D[d].max(),
                    'label_range': D[d].max() - D[d].min(), 'posterior_width': base.hi - base.lo})
eff = pd.DataFrame(eff); eff.to_csv(f'{OUT}/T_trust_label_noise.csv', index=False); print(eff.round(3).to_string())
cl = eff[(eff.mas == 'ChatDev') & (eff.llm == 'CodeLlama')]
R.set('trust_noise_cl_max_range', float(cl.label_range.max())); R.set('trust_noise_cl_dim', cl.loc[cl.label_range.idxmax(), 'dimension'])
R.set('trust_noise_cl_postwidth', float(cl.loc[cl.label_range.idxmax(), 'posterior_width']))

# ---------------- safety ----------------
nf = ['y'+l for l in LABELS if not l.startswith('3')]
dd['nonver_fail'] = dd[nf].sum(axis=1) > 0
dd['ver_fail'] = (dd['y3.2'] + dd['y3.3']) > 0
dd['escape'] = dd.nonver_fail & dd.ver_fail
dd['premature'] = dd['y3.1'] == 1
sf = dd.groupby(['mas', 'llm', 'bench']).agg(n=('row', 'size'), nonver=('nonver_fail', 'mean'), escape=('escape', 'mean'),
                                                     premature=('premature', 'mean'))
sf['escape_given_fail'] = dd[dd.nonver_fail].groupby(['mas', 'llm', 'bench']).escape.mean()
sf.to_csv(f'{OUT}/T_safety_escape.csv'); print(sf.round(3))
# matched escape: ChatDev vs MetaGPT
b_ = c_ = 0; ea = []; eb = []
for l in ['GPT-4o', 'Qwen', 'CodeLlama']:
    a = dd[(dd.mas == 'ChatDev') & (dd.llm == l)].drop_duplicates('task_id').set_index('task_id')
    b = dd[(dd.mas == 'MetaGPT') & (dd.llm == l)].drop_duplicates('task_id').set_index('task_id')
    k = a.index.intersection(b.index); A, B = a.loc[k, 'escape'], b.loc[k, 'escape']
    b_ += int((A & ~B).sum()); c_ += int((~A & B).sum()); ea += list(A); eb += list(B)
R.set('safety_escape_cd', float(np.mean(ea))); R.set('safety_escape_mg', float(np.mean(eb)))
R.set('safety_escape_p', stats.binomtest(b_, b_ + c_).pvalue); R.set('safety_escape_disc', [b_, c_])
R.set('safety_escape_overall', float(dd.escape.mean())); R.set('safety_escape_given_fail_overall', float(dd[dd.nonver_fail].escape.mean()))
# excess communication in termination storms (ChatDev): words relative to GPT-4o ChatDev median
G = pd.read_csv(f'{OUT}/D_network_metrics.csv'); C = G[G.mas == 'ChatDev']
base = C[C.llm == 'GPT-4o'].words.median(); storm = C[C.max_phase_msgs >= 20]
R.set('safety_storm_excess_words_median', float(storm.words.median() - base)); R.set('safety_storm_words_ratio', float(storm.words.median() / base))
R.save()
