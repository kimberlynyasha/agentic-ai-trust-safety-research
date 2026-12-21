"""Sensitivity: ChatDev vs MetaGPT matched comparison without the duplicated CodeLlama stratum."""
import numpy as np, pandas as pd
from scipy import stats
from common import *
R = Results(); dd = dedup(labelled(load()))
pairs = []
for llm in ['GPT-4o', 'Qwen']:
    a = dd[(dd.mas == 'ChatDev') & (dd.llm == llm)].drop_duplicates('task_id').set_index('task_id')
    b = dd[(dd.mas == 'MetaGPT') & (dd.llm == llm)].drop_duplicates('task_id').set_index('task_id')
    k = a.index.intersection(b.index); pairs.append((a.loc[k], b.loc[k]))
rows = []
for l in LABELS:
    y = 'y' + l
    b_ = sum(int(((A[y] == 1) & (B[y] == 0)).sum()) for A, B in pairs); c_ = sum(int(((A[y] == 0) & (B[y] == 1)).sum()) for A, B in pairs)
    rows.append({'label': l, 'a_only': b_, 'b_only': c_, 'p': stats.binomtest(b_, b_ + c_).pvalue if b_ + c_ else 1.0})
r = pd.DataFrame(rows); r['q'] = bh(r.p); r.to_csv(f'{OUT}/T_matched_sensitivity_noCodeLlama.csv', index=False)
full = pd.read_csv(f'{OUT}/T_matched_comparisons.csv', dtype={'label': str})
full = full[full.comparison.str.startswith('ChatDev vs MetaGPT')].set_index('label')
same = all(((full.loc[l, 'q'] < .05) == (q < .05)) and (np.sign(full.loc[l, 'a_only'] - full.loc[l, 'b_only']) == np.sign(a - b))
           for l, q, a, b in zip(r.label, r.q, r.a_only, r.b_only))
R.set('sens_noCodeLlama_pairs', sum(len(A) for A, _ in pairs)); R.set('sens_noCodeLlama_sig', int((r.q < .05).sum()))
R.set('sens_noCodeLlama_same_conclusions', bool(same)); R.save()
print(r.round(4)); print('same conclusions:', same)
