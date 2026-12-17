"""Interaction-graph and communication-overhead analysis for ChatDev and MetaGPT traces.

Each trace becomes a directed multigraph: nodes = agent roles, a directed edge u->v for
every logged message from u addressed to v. Edge load = number of messages and words.
ChatDev logs dialogue pairs explicitly ("A<->B on : Phase"); MetaGPT uses a fixed
publish/subscribe pipeline (Human->Coder->Tester<->Reviewer), so receivers are assigned
by subscription.
"""
import numpy as np, pandas as pd, warnings, collections
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from common import *
warnings.filterwarnings('ignore')
R = Results()
df = dedup(labelled(load()))

def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n == 0 or x.sum() == 0: return 0.0
    return (2*np.arange(1, n+1) - n - 1) @ x / (n * x.sum())

MGPT_RECV = {'Human': 'SimpleCoder', 'SimpleCoder': 'SimpleTester', 'SimpleTester': 'SimpleReviewer', 'SimpleReviewer': 'SimpleTester'}
def edges(r):
    out = []
    for m in r.msgs:
        recv = m.get('receiver') or MGPT_RECV.get(m['sender'])
        out.append((m['sender'], recv, m.get('phase'), len(m['text'].split())))
    return out

rows, linkrows = [], []
for _, r in df[df.mas.isin(['ChatDev', 'MetaGPT'])].iterrows():
    e = edges(r)
    load = collections.defaultdict(lambda: [0, 0])
    for s, t, ph, w in e:
        load[(s, t)][0] += 1; load[(s, t)][1] += w
    nodes = {s for s, _, _, _ in e} | {t for _, t, _, _ in e}
    E = set(load)
    recip = np.mean([(t, s) in E for (s, t) in E]) if E else 0
    words = np.array([v[1] for v in load.values()])
    phase_turns = collections.Counter(ph for _, _, ph, _ in e if ph)
    row = {'row': r.row, 'mas': r.mas, 'llm': r.llm, 'bench': r.bench, 'task_id': r.task_id,
           'agents': len(nodes), 'links': len(E), 'messages': len(e), 'words': int(words.sum()),
           'words_per_msg': words.sum()/max(len(e), 1), 'reciprocity': recip,
           'link_gini': gini(words), 'max_link_share': words.max()/words.sum() if words.sum() else 0,
           'max_phase_msgs': max(phase_turns.values()) if phase_turns else np.nan,
           'prompt_tokens': r.get('prompt_tokens'), 'completion_tokens': r.get('completion_tokens'),
           'llm_calls': r.get('llm_calls'), 'burden': int(r[Y].sum())}
    for y in Y: row[y] = int(r[y])
    rows.append(row)
    for (s, t), (n, w) in load.items():
        linkrows.append({'row': r.row, 'mas': r.mas, 'llm': r.llm, 'src': s, 'dst': t, 'msgs': n, 'words': w})
G = pd.DataFrame(rows); LK = pd.DataFrame(linkrows)
G['overhead_ratio'] = np.where(G.completion_tokens > 0, G.prompt_tokens / G.completion_tokens, np.nan)
G.to_csv(f'{OUT}/D_network_metrics.csv', index=False); LK.to_csv(f'{OUT}/D_network_links.csv', index=False)

# ---- descriptive table by framework x model ----
desc = G.groupby(['mas', 'llm']).agg(traces=('row', 'size'), agents=('agents', 'median'), links=('links', 'median'),
        messages=('messages', 'median'), words=('words', 'median'), words_per_msg=('words_per_msg', 'median'),
        reciprocity=('reciprocity', 'median'), link_gini=('link_gini', 'median'), max_link_share=('max_link_share', 'median'),
        max_phase_msgs=('max_phase_msgs', 'median'), prompt_tokens=('prompt_tokens', 'median'),
        completion_tokens=('completion_tokens', 'median'), overhead_ratio=('overhead_ratio', 'median'), burden=('burden', 'mean'))
desc.to_csv(f'{OUT}/T_network_descriptive.csv'); print(desc.round(2).to_string())
R.set('net_desc', {f'{a}|{b}': {k: (None if pd.isna(v) else float(v)) for k, v in row.items()} for (a, b), row in desc.iterrows()})

# aggregate link loads (mean words per trace on each directed link)
agg = LK.groupby(['mas', 'llm', 'src', 'dst']).agg(msgs=('msgs', 'sum'), words=('words', 'sum')).reset_index()
ntr = G.groupby(['mas', 'llm']).size()
agg['msgs_per_trace'] = agg.apply(lambda x: x.msgs / ntr[(x.mas, x.llm)], axis=1)
agg['words_per_trace'] = agg.apply(lambda x: x.words / ntr[(x.mas, x.llm)], axis=1)
agg.to_csv(f'{OUT}/T_link_loads.csv', index=False)

# ---- matched ChatDev vs MetaGPT communication cost (same task, same model) ----
cd, mg = G[G.mas == 'ChatDev'].set_index(['llm', 'task_id']), G[G.mas == 'MetaGPT'].set_index(['llm', 'task_id'])
k = cd.index.intersection(mg.index)
ratio = (cd.loc[k, 'words'] / mg.loc[k, 'words'])
R.set('net_matched_pairs', len(k)); R.set('net_words_ratio_median', float(ratio.median()))
R.set('net_words_ratio_by_llm', ratio.groupby(level=0).median().to_dict())
R.set('net_msgs_ratio_by_llm', (cd.loc[k, 'messages'] / mg.loc[k, 'messages']).groupby(level=0).median().to_dict())
w = stats.wilcoxon(cd.loc[k, 'words'], mg.loc[k, 'words']); R.set('net_words_wilcoxon_p', w.pvalue)

# ---- failures vs graph/overhead metrics within ChatDev (model fixed effects, task-clustered SEs) ----
CD = G[G.mas == 'ChatDev'].copy()
CD['log2_msgs'] = np.log2(CD.messages); CD['log2_words'] = np.log2(CD.words)
CD['log2_phase'] = np.log2(CD.max_phase_msgs)
metrics = ['log2_msgs', 'log2_words', 'link_gini', 'reciprocity', 'log2_phase']
for m_ in ['link_gini', 'reciprocity']:
    CD[m_ + '_z'] = (CD[m_] - CD[m_].mean()) / CD[m_].std()
res = []
for l in LABELS:
    y = 'y' + l
    if CD[y].sum() < 5 or CD[y].sum() > len(CD) - 5: continue
    for m_ in metrics:
        v = m_ + '_z' if m_ in ('link_gini', 'reciprocity') else m_
        try:
            fit = smf.glm(f'Q("{y}") ~ {v} + C(llm)', data=CD, family=sm.families.Binomial()).fit(
                cov_type='cluster', cov_kwds={'groups': pd.factorize(CD.task_id)[0]})
            ci = fit.conf_int().loc[v]
            res.append({'label': l, 'metric': m_, 'n_pos': int(CD[y].sum()), 'or': np.exp(fit.params[v]),
                        'lo': np.exp(ci[0]), 'hi': np.exp(ci[1]), 'p': fit.pvalues[v]})
        except Exception as ex:
            print('fit fail', l, m_, ex); break
res = pd.DataFrame(res); res['q'] = bh(res.p); res.to_csv(f'{OUT}/T_network_failure_assoc.csv', index=False)
R.set('net_assoc_tests', len(res)); R.set('net_assoc_sig', int((res.q < .05).sum()))
R.set('net_assoc_sig_list', res[res.q < .05][['label', 'metric', 'or', 'lo', 'hi', 'q']].round(4).to_dict('records'))
print(res[res.q < .05].round(3).to_string())
# burden vs log2 messages within model
bfit = smf.ols('burden ~ log2_msgs + C(llm)', data=CD).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(CD.task_id)[0]})
R.set('net_burden_log2msgs', {'b': bfit.params['log2_msgs'], 'lo': bfit.conf_int().loc['log2_msgs'][0], 'hi': bfit.conf_int().loc['log2_msgs'][1], 'p': bfit.pvalues['log2_msgs']})
# GPT-4o token overhead vs failures
g4 = CD[CD.llm == 'GPT-4o'].copy()
R.set('net_gpt4o_overhead_median', float(g4.overhead_ratio.median()))
R.set('net_gpt4o_overhead_iqr', [float(g4.overhead_ratio.quantile(.25)), float(g4.overhead_ratio.quantile(.75))])
ov = []
for l in LABELS:
    y = 'y' + l
    if 5 <= g4[y].sum() <= len(g4) - 5:
        mw = stats.mannwhitneyu(g4.loc[g4[y] == 1, 'overhead_ratio'], g4.loc[g4[y] == 0, 'overhead_ratio'])
        ov.append({'label': l, 'n_pos': int(g4[y].sum()), 'med_pos': g4.loc[g4[y] == 1, 'overhead_ratio'].median(),
                   'med_neg': g4.loc[g4[y] == 0, 'overhead_ratio'].median(), 'p': mw.pvalue})
ov = pd.DataFrame(ov); ov['q'] = bh(ov.p); ov.to_csv(f'{OUT}/T_gpt4o_overhead.csv', index=False)
R.set('net_overhead_sig', int((ov.q < .05).sum())); print(ov.round(3))
# protocol-termination storms: share of ChatDev traces whose largest phase hits >=20 messages
CD['storm'] = CD.max_phase_msgs >= 20
R.set('net_storm_by_llm', CD.groupby('llm').storm.mean().to_dict())
R.set('net_storm_15_rate', {str(s): float(v) for s, v in CD.groupby('storm')['y1.5'].mean().items()})
R.save()
