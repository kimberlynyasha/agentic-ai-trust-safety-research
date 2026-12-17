"""Compare aggregation methods for every detector: (a) mean over 15 outer folds,
(b) mean over the 3 repetitions of pooled out-of-fold F1, (c) pooled out-of-fold F1 of repetition 0
(the value reported in Table 13, with its bootstrap CI)."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from common import *
z = np.load(f'{OUT}/oof_predictions.npz'); rows, L13, YY = z['rows'], list(z['labels']), z['Y']
pos = {r: i for i, r in enumerate(rows)}
folds = pd.read_csv(f'{OUT}/../colab/metagpt_folds.csv')
F = {rep: folds[f'fold_rep{rep}'].values for rep in range(3)}
tf = pd.read_csv(f'{OUT}/../colab/transformer_predictions.csv', dtype={'label': str})
def tfP(rep):
    P = np.full(YY.shape, -1)
    g = tf[tf.rep == rep]
    P[[pos[r] for r in g.row], [L13.index(l) for l in g.label]] = g.pred.values
    assert (P >= 0).all(); return P
systems = {'Majority rule': lambda rep: z[f'Majority|none|rep{rep}|P'],
           'Model identity only (LR)': lambda rep: z[f'LR|meta|rep{rep}|P'],
           'Length only (LR)': lambda rep: z[f'LR|len|rep{rep}|P'],
           'Frozen ModernBERT + LR': tfP,
           'Text + comm. + model (LR)': lambda rep: z[f'LR|text+comm+meta|rep{rep}|P'],
           'Text + comm. + model (SVM)': lambda rep: z[f'SVM|text+comm+meta|rep{rep}|P']}
out = []
for name, get in systems.items():
    r = {'system': name}
    for m, fn in [('micro_f1', lambda T, P: f1_score(T, P, average='micro', zero_division=0)), ('macro_f1', lambda T, P: f1_score(T, P, average='macro', zero_division=0)),
                  ('micro_p', lambda T, P: precision_score(T, P, average='micro', zero_division=0)), ('micro_r', lambda T, P: recall_score(T, P, average='micro', zero_division=0))]:
        foldv = [fn(YY[F[rep] == k], get(rep)[F[rep] == k]) for rep in range(3) for k in range(5)]
        repv = [fn(YY, get(rep)) for rep in range(3)]
        r[f'{m}_foldmean'] = np.mean(foldv); r[f'{m}_repmean'] = np.mean(repv); r[f'{m}_rep0'] = repv[0]
    out.append(r)
A = pd.DataFrame(out); A.to_csv(f'{OUT}/T_aggregation_check.csv', index=False)
pd.set_option('display.width', 200)
print(A[['system'] + [c for c in A.columns if c.startswith(('micro_f1', 'macro_f1'))]].round(3).to_string())
print(A[['system', 'micro_p_foldmean', 'micro_p_repmean', 'micro_r_foldmean', 'micro_r_repmean']].round(3).to_string())
for c in ['micro_f1_foldmean', 'micro_f1_repmean', 'micro_f1_rep0', 'macro_f1_foldmean', 'macro_f1_repmean', 'macro_f1_rep0']:
    print(c, 'ranking:', list(A.sort_values(c, ascending=False).system))
