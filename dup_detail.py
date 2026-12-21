import numpy as np, pandas as pd, itertools
from common import *
R = Results(); lab = labelled(load())
out = {}
for (mas, llm), s in lab.groupby(['mas','llm']):
    groups = [x for _, x in s.groupby('traj') if len(x) > 1]
    if not groups: continue
    A=[];B=[]
    for x in groups:
        for a,b in itertools.combinations(range(len(x)),2):
            A.append(x[Y].iloc[a].values); B.append(x[Y].iloc[b].values)
    A=np.array(A);B=np.array(B)
    a=np.r_[A.ravel(),B.ravel()]; b=np.r_[B.ravel(),A.ravel()]
    po=(a==b).mean(); pe=a.mean()**2+(1-a.mean())**2
    out[f'{mas}|{llm}']={'groups':len(groups),'pairs':len(A),'agreement':po,'kappa':(po-pe)/(1-pe),
        'identical_groups':float(np.mean([(x[Y].nunique()<=1).all() for x in groups])),
        'mean_hamming':float(np.abs(A-B).sum(1).mean())}
    # are timestamps present? (identical text incl. timestamps => same run)
    out[f'{mas}|{llm}']['has_timestamps']=bool(pd.Series(groups[0].traj.iloc[0]).str.contains(r'\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}').iloc[0])
print(pd.DataFrame(out).T)
R.set('dup_by_cfg', out); R.save()
