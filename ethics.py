"""Ethics-related audits of the released traces.
(1) Accountability: does each framework's log record who sent each message, to whom, when,
    at which protocol step, with which model and at what token cost? Structural patterns were
    identified by inspecting each framework's log format; presence is measured on every trace.
(2) Privacy exposure: counts of traces containing local user paths, e-mail addresses,
    credential-like strings or IP addresses. Matches are counted, never printed.
"""
import re, numpy as np, pandas as pd, collections
from common import *
R = Results(); dd = dedup(labelled(load()))
AUDIT = {
 'AG2':        {'sender': r"(?m)^\s*name: \w+|'name': '\w+'"},
 'AppWorld':   {'sender': r'Response from \w+ Agent', 'receiver': r'Message to \w+ Agent'},
 'ChatDev':    {'sender': r'INFO\] [^:\n]+: \*\*', 'receiver': r'\*\*[^*\n]+<->[^*\n]+ on :', 'timestamp': r'(?m)^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} INFO\]',
                'step': r' on : \w+, turn \d+', 'model': r'\*\*model_type\*\*', 'tokens': r'prompt_tokens: \d+'},
 'HyperAgent': {'sender': r'Intern Name: |Planner', 'receiver': r'Intern Name: \w+'},
 'Magentic':   {'sender': r'(?m)^-{10} \w+ -{10}$'},
 'MetaGPT':    {'sender': r'NEW MESSAGES:\s*\n\s*\n\w+:', 'timestamp': r'(?m)^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] NEW MESSAGES'},
 'OpenManus':  {'sender': r'app\.agent\.', 'timestamp': r'(?m)^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+ \| ', 'step': r'app\.flow\.planning',
                'tokens': r'Token usage: Input=\d+'},
}
FIELDS = ['sender', 'receiver', 'timestamp', 'step', 'model', 'tokens']
# generic fallbacks used only to confirm absence of a field that has no structural pattern
GENERIC = {'tokens': r'(?i)prompt_tokens|completion_tokens|token usage|total_tokens', 'model': r'(?i)model_type|"model"\s*:|model=',
           'timestamp': r'(?m)^\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}', 'receiver': r'(?i)\bTO: |recipient|<->|Message to '}
rows = []
for fw in FW_ORDER:
    s = dd[dd.mas == fw].traj
    row = {'framework': fw, 'traces': len(s)}
    for f in FIELDS:
        pat = AUDIT[fw].get(f)
        row[f] = s.str.contains(pat, regex=True).mean() if pat else 0.0
        row[f + '_generic'] = s.str.contains(GENERIC[f], regex=True).mean() if f in GENERIC else np.nan
    row['score'] = sum(row[f] >= 0.9 for f in FIELDS)
    rows.append(row)
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/T_accountability.csv', index=False)
print(A[['framework', 'traces'] + FIELDS + ['score'] + [f + '_generic' for f in GENERIC]].round(2).to_string())
R.set('acct_scores', dict(zip(A.framework, A.score.astype(int))))
R.set('acct_receiver_frameworks', [f for f, v in zip(A.framework, A.receiver) if v >= .9])

PRIV = {
 'Local user path': r'(?:/home/|/Users/|/data/user_data/|C:\\\\Users\\\\)([A-Za-z0-9._-]+)[/\\\\]',
 'E-mail address': r'(?<![@\w])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|edu|gov|io|ai|co|uk|de|fr|tr|cn|jp|in|us|info|me|ca|au|nl|it|es|ch|se|br|ru|kr)\b',
 'API-key-like string': r'\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{36}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,})',
 'IPv4 address': r'\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b',
}
PLACEHOLDER = re.compile(r'(?i)example|test|your|xxx|dummy|fake|sample|\.\.\.|<|placeholder|foo|bar|user@|john|jane|doe|@chatdev\.com|@domain\.|@email\.com|@company\.com|@mail\.com')
NONROUTE = re.compile(r'^(?:127\.|0\.|255\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)')
res = []; users = collections.Counter(); keyfps = set()
for fw in FW_ORDER:
    s = dd[dd.mas == fw].traj
    r = {'framework': fw, 'traces': len(s)}
    for name, pat in PRIV.items():
        hit = 0; hit_real = 0
        for t in s:
            ms = [m.group(0) for m in re.finditer(pat, t)]
            if not ms: continue
            hit += 1
            if name == 'Local user path':
                for m in re.finditer(pat, t): users[m.group(1)] += 1
                hit_real += 1
            elif name == 'IPv4 address':
                if any(not NONROUTE.match(m) and not re.match(r'^\d+\.\d+\.\d+\.\d+$', m) is None for m in ms) and any(not NONROUTE.match(m) for m in ms):
                    hit_real += 1
            else:
                real = [m for m in ms if not PLACEHOLDER.search(m)]
                if real: hit_real += 1
                if name == 'API-key-like string':
                    for m in real: keyfps.add((m[:3], len(m)))
        r[name] = hit; r[name + ' (non-placeholder)'] = hit_real
    res.append(r)
P = pd.DataFrame(res); P.to_csv(f'{OUT}/T_privacy_exposure.csv', index=False)
print(P.to_string())
R.set('priv_user_path_traces', int(P['Local user path'].sum())); R.set('priv_distinct_usernames', len(users))
R.set('priv_email_traces', int(P['E-mail address (non-placeholder)'].sum()))
R.set('priv_key_traces', int(P['API-key-like string (non-placeholder)'].sum()))
R.set('priv_key_shapes', sorted({f'{a}...len{b}' for a, b in keyfps}))
R.set('priv_ip_traces', int(P['IPv4 address (non-placeholder)'].sum()))
R.set('priv_total_traces', len(dd))
anyexp = dd.traj.apply(lambda t: bool(re.search(PRIV['Local user path'], t)))
R.set('priv_user_path_frac', float(anyexp.mean()))
R.save()
dom = collections.Counter()
for fw in FW_ORDER:
    for t in dd[dd.mas == fw].traj:
        for m in re.finditer(PRIV['E-mail address'], t):
            if not PLACEHOLDER.search(m.group(0)): dom[(fw, m.group(0).split('@')[1].lower())] += 1
print('email domains (framework, domain):', dom.most_common(12))
print('distinct usernames:', len(users), 'key shapes:', R.d['priv_key_shapes'])
