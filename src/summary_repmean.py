"""Recompute the detection summary with one aggregation for every system:
point estimate = mean over the three repetitions of pooled out-of-fold F1;
95% CI = task-clustered bootstrap (1,000 resamples of tasks) of that same three-repetition mean;
paired differences computed on the same resamples. Fold SD is over the 15 outer folds."""
import json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from common import *
R = Results()
z = np.load(f'{OUT}/oof_predictions.npz'); rows, L13, YY, groups = z['rows'], list(z['labels']), z['Y'], z['groups']
pos = {r: i for i, r in enumerate(rows)}
tf = pd.read_csv(f'{OUT}/../colab/transformer_predictions.csv', dtype={'label': str})
def tfP(rep):
    P = np.full(YY.shape, -1); g = tf[tf.rep == rep]
    P[[pos[r] for r in g.row], [L13.index(l) for l in g.label]] = g.pred.values; return P
def preds(key):
    if key == 'Transformer-emb+LR': return [tfP(r) for r in range(3)]
    return [z[f'{key}|rep{r}|P'] for r in range(3)]
ut = np.unique(groups); rng = np.random.default_rng(7)
boot = [np.concatenate([np.where(groups == g)[0] for g in rng.choice(ut, len(ut))]) for _ in range(1000)]
mi = lambda T, P: f1_score(T, P, average='micro', zero_division=0)
ma = lambda T, P: f1_score(T, P, average='macro', zero_division=0)
cache = {}
def stats_for(key):
    Ps = preds(key)
    pt = {'micro': np.mean([mi(YY, P) for P in Ps]), 'macro': np.mean([ma(YY, P) for P in Ps])}
    bs = {'micro': np.array([np.mean([mi(YY[b], P[b]) for P in Ps]) for b in boot]),
          'macro': np.array([np.mean([ma(YY[b], P[b]) for P in Ps]) for b in boot])}
    cache[key] = (pt, bs); return pt, bs
S = pd.read_csv(f'{OUT}/T_ml_summary.csv')
keymap = {}
for i, r in S.iterrows():
    k = 'Transformer-emb+LR' if r.model.startswith('Transformer') else f"{r.model}|{'none' if r.model == 'Majority' else r.features}"
    pt, bs = stats_for(k); keymap[(r.model, r.features)] = k
    for m in ['micro', 'macro']:
        S.loc[i, f'{m}_f1_pooled'] = pt[m]; S.loc[i, f'{m}_f1_lo'] = np.quantile(bs[m], .025); S.loc[i, f'{m}_f1_hi'] = np.quantile(bs[m], .975)
S['aggregation'] = 'mean of 3 repetitions of pooled OOF F1; CI: task bootstrap of that mean'
S.to_csv(f'{OUT}/T_ml_summary.csv', index=False)
def diff(a, b):
    out = {}
    for m in ['micro', 'macro']:
        d = cache[a][1][m] - cache[b][1][m]
        out[f'{m}_f1'] = {'diff': float(cache[a][0][m] - cache[b][0][m]), 'lo': float(np.quantile(d, .025)), 'hi': float(np.quantile(d, .975))}
    return out
full, svm, nometa, meta, ln, maj, tfk = 'LR|text+comm+meta', 'SVM|text+comm+meta', 'LR|text+comm', 'LR|meta', 'LR|len', 'Majority|none', 'Transformer-emb+LR'
pairs = {'LR_vs_SVM_full': (full, svm), 'LR_full_vs_nometa': (full, nometa), 'LR_full_vs_meta_only': (full, meta),
         'LR_full_vs_len_only': (full, ln), 'LR_full_vs_majority': (full, maj)}
mp = {}
for n, (a, b) in pairs.items():
    for m, v in diff(a, b).items(): mp[f'{n}::{m}'] = v
R.set('ml_paired', mp)
for ref, (a, b) in {'LR|text+comm+meta|rep0': (tfk, full), 'LR|meta|rep0': (tfk, meta)}.items():
    for m, v in diff(a, b).items(): R.set(f'tf_paired::Transformer-emb+LR::vs::{ref}::{m}', v)
R.set('ml_aggregation', 'mean over three repetitions of pooled out-of-fold F1')
R.save()
print(S[['model', 'features', 'micro_f1_pooled', 'micro_f1_lo', 'micro_f1_hi', 'macro_f1_pooled', 'macro_f1_lo', 'macro_f1_hi']].round(3).to_string())
for k, v in mp.items(): print(k, {a: round(b, 3) for a, b in v.items()})
for a, b in [(tfk, full), (tfk, meta)]: print(a, 'vs', b, {k: {x: round(y, 3) for x, y in v.items()} for k, v in diff(a, b).items()})
