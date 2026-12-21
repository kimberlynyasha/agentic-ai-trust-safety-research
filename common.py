import numpy as np, pandas as pd, json, os
LABELS = ['1.1','1.2','1.3','1.4','1.5','2.1','2.2','2.3','2.4','2.5','2.6','3.1','3.2','3.3']
Y = ['y'+l for l in LABELS]
NAMES = {'1.1':'Disobey task specification','1.2':'Disobey role specification','1.3':'Step repetition',
 '1.4':'Loss of conversation history','1.5':'Unaware of termination conditions','2.1':'Conversation reset',
 '2.2':'Fail to ask for clarification','2.3':'Task derailment','2.4':'Information withholding',
 '2.5':"Ignored other agent's input",'2.6':'Reasoning-action mismatch','3.1':'Premature termination',
 '3.2':'No or incomplete verification','3.3':'Incorrect verification'}
FW_ORDER = ['AG2','AppWorld','ChatDev','HyperAgent','Magentic','MetaGPT','OpenManus']
OUT = os.path.join(os.path.dirname(__file__), '..', 'results')

def load():
    return pd.read_pickle(os.path.join(OUT, 'traces.pkl'))

def labelled(df):
    return df[df[Y].notna().all(axis=1)].copy()

def dedup(df):
    """Drop exact-duplicate trajectories, keeping the first occurrence in file order."""
    return df.sort_values('row').drop_duplicates('traj', keep='first').copy()

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for i in range(n-1, -1, -1):
        j = o[i]; prev = min(prev, p[j]*n/(i+1)); q[j] = prev
    return q

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (c-h, c+h)

class Results:
    def __init__(self, path=os.path.join(OUT, 'key_numbers.json')):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}
    def set(self, k, v):
        if isinstance(v, (np.floating, np.integer)): v = v.item()
        self.d[k] = v
    def save(self):
        # merge with what is on disk so that scripts run in parallel do not drop each other's keys
        cur = json.load(open(self.path)) if os.path.exists(self.path) else {}
        cur.update(self.d)
        json.dump(cur, open(self.path, 'w'), indent=1, sort_keys=True)
