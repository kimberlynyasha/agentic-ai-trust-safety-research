"""Turn colab/transformer_predictions.csv into rows of the paper's classification table.
Usage: python src/ingest_transformer.py colab/transformer_predictions.csv
Metrics, bootstrap resamples and paired comparisons are identical to src/ml.py."""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from common import *
R = Results()
z = np.load(f'{OUT}/oof_predictions.npz'); rows, L13, YY, groups = z['rows'], list(z['labels']), z['Y'], z['groups']
pos = {r: i for i, r in enumerate(rows)}
pred = pd.read_csv(sys.argv[1], dtype={'label': str})
def metrics(T, P, S):
    o = {'micro_p': precision_score(T, P, average='micro', zero_division=0), 'micro_r': recall_score(T, P, average='micro', zero_division=0),
         'micro_f1': f1_score(T, P, average='micro', zero_division=0), 'macro_f1': f1_score(T, P, average='macro', zero_division=0),
         'weighted_f1': f1_score(T, P, average='weighted', zero_division=0)}
    if S is not None:
        ok = [j for j in range(T.shape[1]) if 0 < T[:, j].sum() < len(T)]
        o['micro_prauc'] = average_precision_score(T[:, ok], S[:, ok], average='micro'); o['macro_prauc'] = average_precision_score(T[:, ok], S[:, ok], average='macro')
    return o
ut = np.unique(groups); rng = np.random.default_rng(7)
boot_idx = [np.concatenate([np.where(groups == g)[0] for g in rng.choice(ut, len(ut))]) for _ in range(1000)]
summary = pd.read_csv(f'{OUT}/T_ml_summary.csv'); summary = summary[~summary.model.str.startswith('Transformer')]
new = []
for model, g in pred.groupby('model'):
    reps = sorted(g.rep.unique()); folds_scores = []; mats = {}
    for rep in reps:
        P = np.full(YY.shape, -1); S = np.zeros(YY.shape); F = np.full(len(rows), -1)
        for _, r in g[g.rep == rep].iterrows():
            i, j = pos[r.row], L13.index(r.label); P[i, j] = r.pred; S[i, j] = r.score; F[i] = r.fold
        assert (P >= 0).all(), f'{model} rep {rep}: missing predictions'
        mats[rep] = (P, S)
        folds_scores += [metrics(YY[F == k], P[F == k], S[F == k]) for k in range(5)]
    fs = pd.DataFrame(folds_scores); P0, S0 = mats[reps[0]]
    bs = pd.DataFrame([metrics(YY[b], P0[b], None) for b in boot_idx]); pooled = metrics(YY, P0, S0)
    row = {'model': model, 'features': f"encoder:{g.encoder.iloc[0].split('/')[-1]}" if 'encoder' in g else 'encoder'}
    for k in fs.columns: row[k + '_mean'] = fs[k].mean(); row[k + '_sd'] = fs[k].std()
    for k in ['micro_f1', 'macro_f1']:
        row[k + '_pooled'] = pooled[k]; row[k + '_lo'] = bs[k].quantile(.025); row[k + '_hi'] = bs[k].quantile(.975)
    new.append(row)
    for ref in ['LR|text+comm+meta|rep0', 'LR|meta|rep0']:
        Pr = z[ref + '|P']
        for key in ['micro_f1', 'macro_f1']:
            d = np.array([metrics(YY[b], P0[b], None)[key] - metrics(YY[b], Pr[b], None)[key] for b in boot_idx])
            R.set(f'tf_paired::{model}::vs::{ref}::{key}', {'diff': metrics(YY, P0, None)[key] - metrics(YY, Pr, None)[key],
                                                              'lo': float(np.quantile(d, .025)), 'hi': float(np.quantile(d, .975))})
    R.set(f'tf_reps::{model}', [int(r) for r in reps])
pd.concat([summary, pd.DataFrame(new)]).to_csv(f'{OUT}/T_ml_summary.csv', index=False)
R.save(); print(pd.DataFrame(new)[['model', 'micro_f1_mean', 'micro_f1_lo', 'micro_f1_hi', 'macro_f1_mean']].round(3))
print('Now run: python src/make_tables.py, then rebuild the PDF.')
