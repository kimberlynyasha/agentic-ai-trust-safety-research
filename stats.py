"""Descriptive and inferential statistics (dataset accounting, judge consistency,
co-occurrence, length associations, controlled framework/model comparisons)."""
import numpy as np, pandas as pd, itertools, warnings
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from common import *
warnings.filterwarnings('ignore')
rng = np.random.default_rng(20261216)
R = Results()
raw = load(); lab = labelled(raw); dd = dedup(lab)

# ---------- A1 accounting ----------
acc = raw.groupby(['mas','llm','bench']).size().rename('raw').to_frame()
acc['labelled'] = lab.groupby(['mas','llm','bench']).size()
acc['labelled_unique'] = dd.groupby(['mas','llm','bench']).size()
acc['distinct_tasks'] = dd.groupby(['mas','llm','bench']).task_id.nunique()
acc = acc.fillna(0).astype(int)
acc.to_csv(f'{OUT}/T_accounting.csv')
R.set('n_raw', len(raw)); R.set('n_labelled', len(lab)); R.set('n_dedup', len(dd))
R.set('n_dup_rows_removed', len(lab)-len(dd))
print(acc); print('dedup by mas', dd.groupby('mas').size().to_dict())
R.set('dedup_by_mas', dd.groupby('mas').size().to_dict())

# ---------- A2 judge consistency on duplicated trajectories ----------
g = lab.groupby('traj')
pairs = []
groups = [x for _, x in g if len(x) > 1]
for x in groups:
    for a, b in itertools.combinations(range(len(x)), 2):
        pairs.append((x[Y].iloc[a].values, x[Y].iloc[b].values))
A = np.array([p[0] for p in pairs]); B = np.array([p[1] for p in pairs])
rows = []
for j, l in enumerate(LABELS):
    a, b = np.r_[A[:, j], B[:, j]], np.r_[B[:, j], A[:, j]]   # symmetric (Scott's pi style)
    po = (a == b).mean(); pe = a.mean()**2 + (1-a.mean())**2
    kap = (po-pe)/(1-pe) if pe < 1 else np.nan
    rows.append({'label': l, 'pos_rate': a.mean(), 'agreement': po, 'kappa': kap})
jc = pd.DataFrame(rows); jc.to_csv(f'{OUT}/T_judge_consistency.csv', index=False)
ident = np.mean([(x[Y].nunique() <= 1).all() for x in groups])
po_all = (A == B).mean(); a_all = np.r_[A.ravel(), B.ravel()]; b_all = np.r_[B.ravel(), A.ravel()]
pe_all = a_all.mean()**2 + (1-a_all.mean())**2
R.set('dup_groups', len(groups)); R.set('dup_pairs', len(pairs))
R.set('dup_groups_identical_frac', ident); R.set('dup_pooled_agreement', po_all)
R.set('dup_pooled_kappa', (po_all-pe_all)/(1-pe_all))
R.set('dup_mean_hamming', float(np.abs(A-B).sum(1).mean()))
R.set('dup_groups_by_cfg', {f'{k[0]}|{k[1]}': int(v) for k, v in pd.Series([(x.mas.iloc[0], x.llm.iloc[0]) for x in groups]).value_counts().items()})
print(jc.round(3)); print('identical groups', ident, 'pooled kappa', R.d['dup_pooled_kappa'])

# ---------- A3 per-framework rates (dedup) ----------
rt = []
for fw in FW_ORDER:
    s = dd[dd.mas == fw]
    for l in LABELS:
        k = int(s['y'+l].sum()); n = len(s); lo, hi = wilson(k, n)
        rt.append({'framework': fw, 'label': l, 'k': k, 'n': n, 'rate': k/n, 'lo': lo, 'hi': hi})
pd.DataFrame(rt).to_csv(f'{OUT}/T_rates_by_framework.csv', index=False)
dd['burden'] = dd[Y].sum(1)
bur = dd.groupby('mas').burden.agg(['size','mean','median','std']).reindex(FW_ORDER)
bur.to_csv(f'{OUT}/T_burden_by_framework.csv'); print(bur.round(3))
# pooled tests kept only as descriptive (confounded)
chi = []
for l in LABELS:
    ct = pd.crosstab(dd.mas, dd['y'+l]).reindex(columns=[0,1], fill_value=0)
    c2, p, dof, _ = stats.chi2_contingency(ct)
    chi.append({'label': l, 'chi2': c2, 'p': p, 'cramers_v': np.sqrt(c2/(len(dd)*min(ct.shape[0]-1, 1)))})
chi = pd.DataFrame(chi); chi['q'] = bh(chi.p); chi.to_csv(f'{OUT}/T_pooled_chi2_descriptive.csv', index=False)
kw = stats.kruskal(*[dd[dd.mas == f].burden for f in FW_ORDER]); R.set('kw_H_dedup', kw.statistic); R.set('kw_p_dedup', kw.pvalue)

# ---------- A4 co-occurrence in MetaGPT ----------
mg = dd[dd.mas == 'MetaGPT'].reset_index(drop=True)
L13 = [l for l in LABELS if mg['y'+l].sum() > 0]; Y13 = ['y'+l for l in L13]
R.set('mgpt_n', len(mg)); R.set('mgpt_tasks', mg.task_id.nunique()); R.set('mgpt_labels', L13)
M = mg[Y13].values.astype(float); N = len(M)
tasks = mg.task_id.values; ut = np.unique(tasks); tidx = {t: i for i, t in enumerate(ut)}
T = np.zeros((len(ut), N)); T[[tidx[t] for t in tasks], np.arange(N)] = 1
def phi_lift(w):
    n = w.sum(); p = (w @ M)/n; co = (M.T * w) @ M / n
    num = co - np.outer(p, p); den = np.sqrt(np.outer(p*(1-p), p*(1-p)))
    with np.errstate(all='ignore'):
        return num/den, co/np.outer(p, p)
phi0, lift0 = phi_lift(np.ones(N))
B_ = 2000; bp = np.empty((B_, len(L13), len(L13))); bl = np.empty_like(bp)
for b in range(B_):
    cnt = np.bincount(rng.integers(0, len(ut), len(ut)), minlength=len(ut))
    w = cnt @ T; bp[b], bl[b] = phi_lift(w)
rows = []
for i, j in itertools.combinations(range(len(L13)), 2):
    a, c = M[:, i], M[:, j]
    O = int((a*c).sum()); E = a.sum()*c.sum()/N
    tab = np.array([[O, int((a*(1-c)).sum())], [int(((1-a)*c).sum()), int(((1-a)*(1-c)).sum())]])
    OR_f, p_f = stats.fisher_exact(tab)
    # Cochran-Mantel-Haenszel across the four model configurations
    st = []
    for _, s in mg.groupby('llm'):
        x, y = s['y'+L13[i]].values, s['y'+L13[j]].values
        st.append(np.array([[((x==1)&(y==1)).sum(), ((x==1)&(y==0)).sum()], [((x==0)&(y==1)).sum(), ((x==0)&(y==0)).sum()]]) + 0.0)
    stt = sm.stats.StratifiedTable([t + 0.5*(t.min()==0) for t in st])
    rows.append({'a': L13[i], 'b': L13[j], 'n_a': int(a.sum()), 'n_b': int(c.sum()), 'observed': O, 'expected': E,
                 'lift': lift0[i, j], 'lift_lo': np.nanpercentile(bl[:, i, j], 2.5), 'lift_hi': np.nanpercentile(bl[:, i, j], 97.5),
                 'phi': phi0[i, j], 'phi_lo': np.nanpercentile(bp[:, i, j], 2.5), 'phi_hi': np.nanpercentile(bp[:, i, j], 97.5),
                 'fisher_or': OR_f, 'fisher_p': p_f, 'mh_or': stt.oddsratio_pooled, 'cmh_p': stt.test_null_odds(correction=True).pvalue})
co = pd.DataFrame(rows); co['fisher_q'] = bh(co.fisher_p); co['cmh_q'] = bh(co.cmh_p)
co['robust_sig'] = (co.cmh_q < 0.05) & ((co.phi_lo > 0) | (co.phi_hi < 0))
co.to_csv(f'{OUT}/T_cooccurrence_metagpt.csv', index=False)
R.set('co_pairs', len(co)); R.set('co_sig_fisher_naive', int((co.fisher_q < 0.05).sum()))
R.set('co_sig_cmh', int((co.cmh_q < 0.05).sum())); R.set('co_sig_robust', int(co.robust_sig.sum()))
R.set('co_sig_robust_pos', int((co.robust_sig & (co.phi > 0)).sum())); R.set('co_sig_robust_neg', int((co.robust_sig & (co.phi < 0)).sum()))
for a, b in [('3.2','3.3'), ('2.5','3.2'), ('1.3','2.5'), ('1.5','2.3'), ('1.1','1.5'), ('1.3','1.5'), ('1.1','2.3')]:
    r = co[(co.a == a) & (co.b == b)].iloc[0]
    R.set(f'co_{a}_{b}', {k: (float(r[k]) if not isinstance(r[k], str) else r[k]) for k in ['observed','expected','lift','lift_lo','lift_hi','phi','phi_lo','phi_hi','mh_or','cmh_q','fisher_or']})
print(co.sort_values('phi', ascending=False).head(8)[['a','b','observed','expected','lift','phi','phi_lo','phi_hi','mh_or','cmh_q']].round(3))
print(co.sort_values('phi').head(5)[['a','b','observed','expected','lift','phi','phi_lo','phi_hi','cmh_q']].round(3))

# ---------- A5 message length, controlled ----------
def words(s): return len(s.split())
mg['total_words'] = mg.msgs.apply(lambda m: sum(words(x['text']) for x in m if x['sender'] != 'Human'))
mg['coder_words'] = mg.msgs.apply(lambda m: sum(words(x['text']) for x in m if x['sender'] == 'SimpleCoder'))
mg['req_words'] = mg.msgs.apply(lambda m: sum(words(x['text']) for x in m if x['sender'] == 'Human'))
mg['log2_total'] = np.log2(mg.total_words.clip(lower=1)); mg['log2_coder'] = np.log2(mg.coder_words.clip(lower=1))
mg[['row','task_id','llm','bench','total_words','coder_words','req_words']+Y13].to_csv(f'{OUT}/D_metagpt_lengths.csv', index=False)
R.set('mgpt_total_words_median_by_llm', mg.groupby('llm').total_words.median().to_dict())
kw_len = stats.kruskal(*[s.total_words for _, s in mg.groupby('llm')]); R.set('len_by_llm_kw_p', kw_len.pvalue)
lr = []
for l in L13:
    y = 'y'+l
    mw = stats.mannwhitneyu(mg.loc[mg[y]==1, 'total_words'], mg.loc[mg[y]==0, 'total_words'])
    rbc = 2*mw.statistic/(mg[y].sum()*(len(mg)-mg[y].sum())) - 1
    out = {'label': l, 'n_pos': int(mg[y].sum()), 'median_pos': mg.loc[mg[y]==1,'total_words'].median(),
           'median_neg': mg.loc[mg[y]==0,'total_words'].median(), 'mw_rbc': rbc, 'mw_p': mw.pvalue}
    for name, f in [('unadj', f'Q("{y}") ~ log2_total'), ('adj', f'Q("{y}") ~ log2_total + C(llm)'),
                    ('coder_adj', f'Q("{y}") ~ log2_coder + C(llm)')]:
        try:
            m = smf.glm(f, data=mg, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(mg.task_id)[0]})
            v = [c for c in m.params.index if c.startswith('log2')][0]
            ci = m.conf_int().loc[v]
            out.update({f'{name}_or': np.exp(m.params[v]), f'{name}_lo': np.exp(ci[0]), f'{name}_hi': np.exp(ci[1]), f'{name}_p': m.pvalues[v]})
        except Exception as e:
            out.update({f'{name}_or': np.nan, f'{name}_p': np.nan})
    lr.append(out)
lr = pd.DataFrame(lr)
for c in ['mw','unadj','adj','coder_adj']:
    lr[f'{c}_q'] = bh(lr[f'{c}_p'].fillna(1))
lr.to_csv(f'{OUT}/T_length_controlled.csv', index=False)
R.set('len_sig_mw', int((lr.mw_q < .05).sum())); R.set('len_sig_unadj', int((lr.unadj_q < .05).sum()))
R.set('len_sig_adj', int((lr.adj_q < .05).sum())); R.set('len_sig_coder_adj', int((lr.coder_adj_q < .05).sum()))
R.set('len_1.5', lr[lr.label=='1.5'].iloc[0].to_dict())
print(lr[['label','n_pos','median_pos','median_neg','mw_rbc','mw_q','unadj_or','unadj_q','adj_or','adj_lo','adj_hi','adj_q','coder_adj_or','coder_adj_q']].round(3))
mg.drop(columns=['traj']).to_pickle(f'{OUT}/metagpt_feat.pkl')

# ---------- A6 controlled framework and model comparisons (matched on task) ----------
def matched(df_a, df_b, key):
    a = df_a.drop_duplicates(key).set_index(key); b = df_b.drop_duplicates(key).set_index(key)
    k = a.index.intersection(b.index); return a.loc[k], b.loc[k]
def mcnemar_block(pairs, tag):
    res = []
    for l in LABELS:
        y = 'y'+l
        b = sum(int(((A[y]==1)&(B[y]==0)).sum()) for A, B in pairs); c = sum(int(((A[y]==0)&(B[y]==1)).sum()) for A, B in pairs)
        ra = np.mean(np.concatenate([A[y].values for A, _ in pairs])); rb = np.mean(np.concatenate([B[y].values for _, B in pairs]))
        p = stats.binomtest(b, b+c, 0.5).pvalue if b+c > 0 else 1.0
        res.append({'comparison': tag, 'label': l, 'rate_a': ra, 'rate_b': rb, 'a_only': b, 'b_only': c,
                    'or_matched': (b+0.5)/(c+0.5), 'p': p})
    r = pd.DataFrame(res); r['q'] = bh(r.p)
    ba = np.concatenate([A[Y].sum(1).values for A, _ in pairs]); bb = np.concatenate([B[Y].sum(1).values for _, B in pairs])
    w = stats.wilcoxon(ba, bb) if np.any(ba != bb) else None
    return r, {'n_pairs': len(ba), 'burden_a': ba.mean(), 'burden_b': bb.mean(), 'wilcoxon_p': w.pvalue if w else 1.0}
comps = []; summ = {}
# ChatDev vs MetaGPT within each model, same benchmark, matched on task
pairs = []
for llm in ['GPT-4o', 'CodeLlama', 'Qwen']:
    a, b = matched(dd[(dd.mas=='ChatDev')&(dd.llm==llm)], dd[(dd.mas=='MetaGPT')&(dd.llm==llm)], 'task_id')
    pairs.append((a, b)); summ[f'pairs_{llm}'] = len(a)
r, s = mcnemar_block(pairs, 'ChatDev vs MetaGPT (same model, benchmark, task)'); comps.append(r); summ['fw'] = s
# OpenManus vs MetaGPT, GPT-4o ProgramDev
a, b = matched(dd[dd.mas=='OpenManus'], dd[(dd.mas=='MetaGPT')&(dd.llm=='GPT-4o')], 'task_id')
r, s = mcnemar_block([(a, b)], 'OpenManus vs MetaGPT (GPT-4o, ProgramDev)'); comps.append(r); summ['om'] = s
# Model effect within MetaGPT: GPT-4o vs Claude (ProgramDev); Qwen vs CodeLlama (ProgramDev-v2)
a, b = matched(dd[(dd.mas=='MetaGPT')&(dd.llm=='GPT-4o')], dd[(dd.mas=='MetaGPT')&(dd.llm=='Claude')], 'task_id')
r, s = mcnemar_block([(a, b)], 'MetaGPT: GPT-4o vs Claude (ProgramDev)'); comps.append(r); summ['model_gc'] = s
a, b = matched(dd[(dd.mas=='MetaGPT')&(dd.llm=='Qwen')], dd[(dd.mas=='MetaGPT')&(dd.llm=='CodeLlama')], 'task_id')
r, s = mcnemar_block([(a, b)], 'MetaGPT: Qwen vs CodeLlama (ProgramDev-v2)'); comps.append(r); summ['model_qc'] = s
a, b = matched(dd[(dd.mas=='ChatDev')&(dd.llm=='Qwen')], dd[(dd.mas=='ChatDev')&(dd.llm=='CodeLlama')], 'task_id')
r, s = mcnemar_block([(a, b)], 'ChatDev: Qwen vs CodeLlama (ProgramDev-v2)'); comps.append(r); summ['model_cd_qc'] = s
comps = pd.concat(comps); comps.to_csv(f'{OUT}/T_matched_comparisons.csv', index=False)
for k, v in summ.items(): R.set(f'match_{k}', v)
for t, r in comps.groupby('comparison'):
    R.set(f'match_sig::{t}', int((r.q < .05).sum()))
print(comps[comps.q < .05][['comparison','label','rate_a','rate_b','a_only','b_only','or_matched','q']].round(3).to_string())
print(summ)
R.save()
