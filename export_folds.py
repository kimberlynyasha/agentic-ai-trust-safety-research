"""Export the exact task-grouped folds used for the linear models, so that other models
(e.g. the transformer baseline in colab/) are evaluated on identical splits."""
import numpy as np, pandas as pd
from common import *
mg = dedup(labelled(load()))
mg = mg[mg.mas == 'MetaGPT'].reset_index(drop=True)
groups = pd.factorize(mg.task_id)[0]
def group_folds(idx_groups, k, seed):          # identical to src/ml.py
    ug = np.unique(idx_groups); rng = np.random.default_rng(seed); rng.shuffle(ug)
    fold_of = {g: i % k for i, g in enumerate(ug)}
    return np.array([fold_of[g] for g in idx_groups])
out = mg[['row', 'task_id', 'llm', 'bench']].copy()
for rep in range(3):
    out[f'fold_rep{rep}'] = group_folds(groups, 5, 1000 + rep)
for l in LABELS:
    if mg['y' + l].sum() > 0: out['y' + l] = mg['y' + l].astype(int)
out.to_csv(f'{OUT}/../colab/metagpt_folds.csv', index=False)
z = np.load(f'{OUT}/oof_predictions.npz')
assert (z['rows'] == out.row.values).all(), 'row order differs from ml.py'
print(out.shape, out.filter(like='fold').nunique().to_dict())
