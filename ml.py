"""Multi-label failure classification on MetaGPT traces.

All splits are grouped by task (the normalised requirement text), so no task appears in
both training and test data. Both models are tuned over the same grid with an inner
grouped CV. Reports repeated grouped 5-fold CV, task-clustered bootstrap CIs on pooled
out-of-fold predictions, simple baselines, and cross-benchmark transfer.
"""
import numpy as np, pandas as pd, itertools, warnings, json, sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from scipy import sparse
from joblib import Parallel, delayed
from common import *
warnings.filterwarnings('ignore')
R = Results()
raw = dedup(labelled(load()))
mg = raw[raw.mas == 'MetaGPT'].reset_index(drop=True)
feat = pd.read_pickle(f'{OUT}/metagpt_feat.pkl').set_index('row')
L13 = [l for l in LABELS if mg['y'+l].sum() > 0]; YY = mg[['y'+l for l in L13]].values.astype(int)
groups = pd.factorize(mg.task_id)[0]

# communication measurements (as in the original manuscript)
def comm(r):
    w = [len(m['text'].split()) for m in r.msgs if m['sender'] != 'Human']
    s = [m['sender'] for m in r.msgs]
    return [len(r.msgs), sum(w), np.mean(w) if w else 0, max(w) if w else 0, min(w) if w else 0,
            len(set(s)), s.count('SimpleCoder'), s.count('SimpleTester'), s.count('SimpleReviewer')]
COMM = np.log1p(np.array([comm(r) for _, r in mg.iterrows()], float))
LEN = COMM[:, [1, 3]]                                   # log total words, log longest message
META = pd.get_dummies(mg.llm).values.astype(float)      # benchmark is implied by the model in MetaGPT
TEXT = mg.traj.values

def build(kind, tr, te):
    """Return train/test design matrices for a feature set, fitted on train only."""
    blocks_tr, blocks_te = [], []
    if 'text' in kind:
        v = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True)
        blocks_tr.append(v.fit_transform(TEXT[tr])); blocks_te.append(v.transform(TEXT[te]))
    for name, M in [('comm', COMM), ('len', LEN), ('meta', META)]:
        if name in kind:
            sc = StandardScaler().fit(M[tr])
            blocks_tr.append(sparse.csr_matrix(sc.transform(M[tr]))); blocks_te.append(sparse.csr_matrix(sc.transform(M[te])))
    return sparse.hstack(blocks_tr).tocsr(), sparse.hstack(blocks_te).tocsr()

GRID = [{'C': c, 'cw': w} for c in [0.01, 0.1, 1, 10] for w in [None, 'balanced']]
def make(model, hp):
    if model == 'LR': return LogisticRegression(C=hp['C'], class_weight=hp['cw'], max_iter=3000, solver='liblinear')
    return LinearSVC(C=hp['C'], class_weight=hp['cw'], max_iter=20000)

def fit_predict(model, hp, Xtr, Ytr, Xte):
    pred = np.zeros((Xte.shape[0], Ytr.shape[1]), int); score = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].min() == Ytr[:, j].max():
            pred[:, j] = Ytr[0, j]; score[:, j] = Ytr[0, j]; continue
        m = make(model, hp).fit(Xtr, Ytr[:, j])
        pred[:, j] = m.predict(Xte); score[:, j] = m.decision_function(Xte)
    return pred, score

def group_folds(idx_groups, k, seed):
    ug = np.unique(idx_groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fold_of = {g: i % k for i, g in enumerate(ug)}
    f = np.array([fold_of[g] for g in idx_groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

def tune(model, kind, tr, seed):
    inner = group_folds(groups[tr], 3, seed + 99)
    mats = [build(kind, tr[a], tr[b]) for a, b in inner]
    best, bs = None, -1
    for hp in GRID:
        P, T = [], []
        for (a, b), (Xa, Xb) in zip(inner, mats):
            p, _ = fit_predict(model, hp, Xa, YY[tr[a]], Xb); P.append(p); T.append(YY[tr[b]])
        s = f1_score(np.vstack(T), np.vstack(P), average='micro', zero_division=0)
        if s > bs: bs, best = s, hp
    return best

def metrics(T, P, S):
    out = {'micro_p': precision_score(T, P, average='micro', zero_division=0), 'micro_r': recall_score(T, P, average='micro', zero_division=0),
           'micro_f1': f1_score(T, P, average='micro', zero_division=0), 'macro_f1': f1_score(T, P, average='macro', zero_division=0),
           'weighted_f1': f1_score(T, P, average='weighted', zero_division=0)}
    if S is not None:
        ok = [j for j in range(T.shape[1]) if 0 < T[:, j].sum() < len(T)]
        out['micro_prauc'] = average_precision_score(T[:, ok], S[:, ok], average='micro')
        out['macro_prauc'] = average_precision_score(T[:, ok], S[:, ok], average='macro')
    return out

def run_outer(model, kind, rep, tune_it=True):
    folds = group_folds(groups, 5, 1000 + rep)
    P = np.zeros_like(YY); S = np.zeros(YY.shape); chosen = []
    for tr, te in folds:
        hp = tune(model, kind, tr, 1000 + rep) if tune_it else {'C': 1, 'cw': 'balanced'}
        chosen.append(hp)
        Xtr, Xte = build(kind, tr, te)
        p, s = fit_predict(model, hp, Xtr, YY[tr], Xte); P[te] = p; S[te] = s
    fold_scores = [metrics(YY[te], P[te], S[te]) for _, te in folds]
    return {'model': model, 'kind': kind, 'rep': rep, 'P': P, 'S': S, 'hp': chosen, 'folds': fold_scores}

CONFIGS = [(m, k) for m in ['LR', 'SVM'] for k in [('text', 'comm', 'meta'), ('text', 'comm'), ('text',), ('len',), ('meta',)]]
REPS = 3
jobs = [(m, k, r) for m, k in CONFIGS for r in range(REPS)]
res = Parallel(n_jobs=2, verbose=0)(delayed(run_outer)(m, k, r) for m, k, r in jobs)

# majority baseline per fold (predict 1 for labels with training prevalence > 0.5)
maj = []
for rep in range(REPS):
    P = np.zeros_like(YY)
    for tr, te in group_folds(groups, 5, 1000 + rep):
        P[te] = (YY[tr].mean(0) > 0.5).astype(int)
    maj.append({'model': 'Majority', 'kind': ('none',), 'rep': rep, 'P': P, 'S': None,
                'folds': [metrics(YY[te], P[te], None) for _, te in group_folds(groups, 5, 1000 + rep)]})
res += maj

# ---- summaries ----
ut = np.unique(groups); rng = np.random.default_rng(7)
boot_idx = [np.concatenate([np.where(groups == g)[0] for g in rng.choice(ut, len(ut))]) for _ in range(1000)]
summary = []
for (m, kind), grp in itertools.groupby(sorted(res, key=lambda x: (x['model'], x['kind'])), key=lambda x: (x['model'], x['kind'])):
    grp = list(grp)
    fs = pd.DataFrame([f for g in grp for f in g['folds']])
    r0 = grp[0]
    pooled = metrics(YY, r0['P'], r0['S'])
    bs = pd.DataFrame([metrics(YY[b], r0['P'][b], None) for b in boot_idx])
    row = {'model': m, 'features': '+'.join(kind)}
    for k in ['micro_p', 'micro_r', 'micro_f1', 'macro_f1', 'weighted_f1', 'micro_prauc', 'macro_prauc']:
        if k in fs: row[k + '_mean'] = fs[k].mean(); row[k + '_sd'] = fs[k].std()
    for k in ['micro_f1', 'macro_f1']:
        row[k + '_pooled'] = pooled[k]; row[k + '_lo'] = bs[k].quantile(.025); row[k + '_hi'] = bs[k].quantile(.975)
    if 'hp' in r0: row['chosen_hp'] = json.dumps([h for g in grp for h in g['hp']])
    summary.append(row)
summary = pd.DataFrame(summary); summary.to_csv(f'{OUT}/T_ml_summary.csv', index=False)
print(summary[['model','features','micro_p_mean','micro_r_mean','micro_f1_mean','micro_f1_sd','micro_f1_lo','micro_f1_hi','macro_f1_mean','macro_f1_lo','macro_f1_hi','micro_prauc_mean','macro_prauc_mean']].round(3).to_string())

# paired bootstrap: LR vs SVM (full features), and full vs no-meta, on pooled OOF predictions of rep 0
def get(m, k): return [r for r in res if r['model'] == m and r['kind'] == k and r['rep'] == 0][0]
full = ('text', 'comm', 'meta')
def paired(a, b, key='micro_f1'):
    d = np.array([metrics(YY[i], a['P'][i], None)[key] - metrics(YY[i], b['P'][i], None)[key] for i in boot_idx])
    return {'diff': metrics(YY, a['P'], None)[key] - metrics(YY, b['P'], None)[key], 'lo': np.quantile(d, .025), 'hi': np.quantile(d, .975)}
cmp = {}
for nm, a, b in [('LR_vs_SVM_full', get('LR', full), get('SVM', full)), ('LR_full_vs_nometa', get('LR', full), get('LR', ('text', 'comm'))),
                 ('SVM_full_vs_nometa', get('SVM', full), get('SVM', ('text', 'comm'))), ('LR_full_vs_meta_only', get('LR', full), get('LR', ('meta',))),
                 ('LR_full_vs_len_only', get('LR', full), get('LR', ('len',))), ('LR_full_vs_majority', get('LR', full), [r for r in res if r['model'] == 'Majority' and r['rep'] == 0][0])]:
    for key in ['micro_f1', 'macro_f1']:
        cmp[f'{nm}::{key}'] = paired(a, b, key)
R.set('ml_paired', cmp); print(pd.DataFrame(cmp).T.round(3))

# per-label table for the two full models (pooled OOF, rep 0) with confusion counts
pl = []
for m in ['LR', 'SVM']:
    r = get(m, full)
    for j, l in enumerate(L13):
        t, p, s = YY[:, j], r['P'][:, j], r['S'][:, j]
        pl.append({'model': m, 'label': l, 'positives': int(t.sum()), 'TP': int(((t == 1) & (p == 1)).sum()), 'FP': int(((t == 0) & (p == 1)).sum()),
                   'FN': int(((t == 1) & (p == 0)).sum()), 'TN': int(((t == 0) & (p == 0)).sum()),
                   'precision': precision_score(t, p, zero_division=0), 'recall': recall_score(t, p, zero_division=0),
                   'f1': f1_score(t, p, zero_division=0), 'pr_auc': average_precision_score(t, s), 'prevalence': t.mean()})
pd.DataFrame(pl).to_csv(f'{OUT}/T_ml_per_label.csv', index=False)

# reviewer's check: precision of always predicting 3.2 and 3.3
P = np.zeros_like(YY); P[:, L13.index('3.2')] = 1; P[:, L13.index('3.3')] = 1
R.set('ml_always_32_33', metrics(YY, P, None))

# ---- cross-benchmark transfer (text+comm; metadata categories are unseen) ----
tr_mask = (mg.bench == 'ProgramDev').values; te_mask = ~tr_mask
xfer = []
for direction, (a, b) in {'ProgramDev->ProgramDev-v2': (tr_mask, te_mask), 'ProgramDev-v2->ProgramDev': (te_mask, tr_mask)}.items():
    tr, te = np.where(a)[0], np.where(b)[0]
    for m in ['LR', 'SVM']:
        hp = tune(m, ('text', 'comm'), tr, 5)
        Xtr, Xte = build(('text', 'comm'), tr, te)
        p, s = fit_predict(m, hp, Xtr, YY[tr], Xte)
        xm = metrics(YY[te], p, s); xm.update({'direction': direction, 'model': m, 'n_train': len(tr), 'n_test': len(te), 'hp': json.dumps(hp)})
        xfer.append(xm)
    P = np.tile((YY[tr].mean(0) > 0.5).astype(int), (len(te), 1))
    xm = metrics(YY[te], P, None); xm.update({'direction': direction, 'model': 'Majority', 'n_train': len(tr), 'n_test': len(te)}); xfer.append(xm)
xfer = pd.DataFrame(xfer); xfer.to_csv(f'{OUT}/T_ml_transfer.csv', index=False); print(xfer.round(3).to_string())
# save out-of-fold predictions for later comparison (e.g. transformer baseline)
oof = {}
for r in res:
    key = f"{r['model']}|{'+'.join(r['kind'])}|rep{r['rep']}"
    oof[key + '|P'] = r['P']
    if r['S'] is not None: oof[key + '|S'] = r['S']
np.savez_compressed(f'{OUT}/oof_predictions.npz', rows=mg.row.values, labels=np.array(L13), Y=YY, groups=groups, **oof)
R.set('ml_tasks', int(len(ut))); R.set('ml_n', len(mg)); R.save()
