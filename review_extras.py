"""Additional analyses requested in review (December 2026).

(1) Task-clustered bootstrap intervals for Magentic (165 traces, 135 tasks), compared with
    the Beta credible intervals, for every trust dimension and for 'all five hold'.
(2) Distinct local user names per framework (counts only; names are never printed or saved).
(3) Leave-one-model-out transfer within a benchmark version (same tasks, different model),
    using the same features, tuning and metrics as the cross-benchmark transfer in ml.py.
"""
import re, collections, json
import numpy as np, pandas as pd
from scipy import stats
from common import *

# ---------------------------------------------------------------- (1) Magentic bootstrap
# same dimension definitions as trust_safety.py (copied so that importing does not re-run that script)
DIMS = {'Task fidelity': ['1.1', '2.3'], 'Protocol reliability': ['1.3', '1.4', '1.5', '2.1'],
        'Cooperation': ['2.2', '2.4', '2.5'], 'Consistency': ['1.2', '2.6'], 'Verification diligence': ['3.1', '3.2', '3.3']}
def dim_fail(df):
    return pd.DataFrame({d: (df[['y'+l for l in ls]].sum(axis=1) > 0).astype(int) for d, ls in DIMS.items()}, index=df.index)
dd = dedup(labelled(load()))
mg = dd[dd.mas == 'Magentic'].reset_index(drop=True)
F = dim_fail(mg); F['All five'] = (F.sum(axis=1) == 0).map({True: 0, False: 1})
tasks = mg.task_id.values; ut = np.unique(tasks)
idx_of = {t: np.where(tasks == t)[0] for t in ut}
rng = np.random.default_rng(2026)
draws = {c: [] for c in F.columns}
for _ in range(2000):
    pick = np.concatenate([idx_of[t] for t in rng.choice(ut, len(ut), replace=True)])
    for c in F.columns:
        s = F[c].values[pick].sum(); n = len(pick)
        draws[c].append((n - s + 1) / (n + 2))
rows = []
for c in F.columns:
    n = len(mg); s = int(F[c].sum()); r = n - s
    blo, bhi = stats.beta.ppf([.025, .975], r + 1, s + 1)
    clo, chi = np.percentile(draws[c], [2.5, 97.5])
    rows.append({'dimension': c, 'n_traces': n, 'n_tasks': len(ut), 'trust': (r + 1) / (n + 2),
                 'beta_lo': blo, 'beta_hi': bhi, 'beta_width': bhi - blo,
                 'cluster_lo': clo, 'cluster_hi': chi, 'cluster_width': chi - clo})
B = pd.DataFrame(rows); B['width_ratio'] = B.cluster_width / B.beta_width
B.to_csv(f'{OUT}/T_magentic_cluster_bootstrap.csv', index=False)
print(B.round(3).to_string())

# ---------------------------------------------------------------- (2) user names per framework
PAT = r'(?:/home/|/Users/|/data/user_data/|C:\\\\Users\\\\)([A-Za-z0-9._-]+)[/\\\\]'
names = {fw: set() for fw in FW_ORDER}
for fw in FW_ORDER:
    for t in dd[dd.mas == fw].traj:
        for m in re.finditer(PAT, t): names[fw].add(m.group(1))
allnames = set().union(*names.values())
U = pd.DataFrame([{'framework': fw, 'distinct_user_names': len(names[fw])} for fw in FW_ORDER]
                 + [{'framework': 'Total (distinct overall)', 'distinct_user_names': len(allnames)}])
U.to_csv(f'{OUT}/T_privacy_usernames_by_framework.csv', index=False)
print(U.to_string(index=False))
del names, allnames

# ---------------------------------------------------------------- (3) leave-one-model-out
# reuse the feature construction, tuning grid and metrics of ml.py without running its experiments
src = open(os.path.join(os.path.dirname(__file__), 'ml.py')).read().split('\nCONFIGS = ')[0]
ns = {'__file__': os.path.join(os.path.dirname(__file__), 'ml.py')}
exec(compile(src, 'ml.py', 'exec'), ns)
mgt, YY, build, tune, fit_predict, metrics = ns['mg'], ns['YY'], ns['build'], ns['tune'], ns['fit_predict'], ns['metrics']
out = []
for bench, (a, b) in [('ProgramDev-v2', ('CodeLlama', 'Qwen')), ('ProgramDev', ('GPT-4o', 'Claude'))]:
    for src_m, dst_m in [(a, b), (b, a)]:
        tr = np.where((mgt.bench == bench) & (mgt.llm == src_m))[0]
        te = np.where((mgt.bench == bench) & (mgt.llm == dst_m))[0]
        for m in ['LR', 'SVM']:
            hp = tune(m, ('text', 'comm'), tr, 5)
            Xtr, Xte = build(('text', 'comm'), tr, te)
            p, s = fit_predict(m, hp, Xtr, YY[tr], Xte)
            xm = metrics(YY[te], p, s); xm.update({'benchmark': bench, 'direction': f'{src_m}->{dst_m}', 'model': m,
                                                   'n_train': len(tr), 'n_test': len(te), 'hp': json.dumps(hp)})
            out.append(xm)
        P = np.tile((YY[tr].mean(0) > 0.5).astype(int), (len(te), 1))
        xm = metrics(YY[te], P, None); xm.update({'benchmark': bench, 'direction': f'{src_m}->{dst_m}', 'model': 'Majority',
                                                  'n_train': len(tr), 'n_test': len(te)})
        out.append(xm)
X = pd.DataFrame(out); X.to_csv(f'{OUT}/T_ml_leave_one_model_out.csv', index=False)
print(X[['benchmark', 'direction', 'model', 'n_train', 'n_test', 'micro_p', 'micro_r', 'micro_f1', 'macro_f1']].round(3).to_string())
