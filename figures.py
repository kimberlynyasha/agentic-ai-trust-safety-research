import numpy as np, pandas as pd, matplotlib, json
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from common import *
os.makedirs(f'{OUT}/figures', exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
INK, INK2, BLUE, ORANGE, GRID = '#191919', '#666666', '#257de0', '#f47230', '#e6e6e6'
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#0f4a96', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#2370cd', '#84b9f3', '#efefef', '#f18a59', '#dc3c3d'])
SHORT = {k: f'{k} {v}' for k, v in NAMES.items()}
def save(fig, name):
    fig.savefig(f'{OUT}/figures/{name}.pdf'); fig.savefig(f'{OUT}/figures/{name}.png'); plt.close(fig)

# Fig A: failure rates by framework (deduplicated), frameworks in fixed order
rt = pd.read_csv(f'{OUT}/T_rates_by_framework.csv', dtype={'label': str})
piv = rt.pivot(index='label', columns='framework', values='rate').loc[LABELS, FW_ORDER]
n = rt.groupby('framework').n.first()[FW_ORDER]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
im = ax.imshow(piv.values, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]; ax.text(j, i, f'{100*v:.0f}', ha='center', va='center', fontsize=7, color='#ffffff' if v > .55 else INK)
ax.set_xticks(range(len(FW_ORDER)), [f'{f}\n(n={n[f]})' for f in FW_ORDER]); ax.set_yticks(range(len(LABELS)), [SHORT[l] for l in LABELS])
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.set_label('Share of traces annotated (%)', color=INK2); cb.set_ticks([0, .5, 1], labels=['0', '50', '100']); cb.outline.set_visible(False)
save(fig, 'fig_rates_by_framework')

# Fig B: failure burden by framework, same order
dd = dedup(labelled(load())); dd['burden'] = dd[Y].sum(axis=1)
fig, ax = plt.subplots(figsize=(6.4, 2.6))
data = [dd[dd.mas == f].burden.values for f in FW_ORDER]
bp = ax.boxplot(data, widths=.5, patch_artist=True, medianprops={'color': INK, 'lw': 1.5}, whiskerprops={'color': INK2}, capprops={'color': INK2},
                flierprops={'marker': 'o', 'ms': 3, 'mfc': 'none', 'mec': INK2}, boxprops={'facecolor': '#cce3fd', 'edgecolor': BLUE})
ax.set_xticks(range(1, 8), [f'{f}\n(n={len(d)})' for f, d in zip(FW_ORDER, data)]); ax.set_ylabel('Failure modes annotated per trace')
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, 'fig_burden_by_framework')

# Fig C: phi matrix in MetaGPT with robust-significance marks
co = pd.read_csv(f'{OUT}/T_cooccurrence_metagpt.csv', dtype={'a': str, 'b': str})
L13 = sorted(set(co.a) | set(co.b), key=LABELS.index); k = len(L13)
Mphi = np.full((k, k), np.nan); sig = np.zeros((k, k), bool)
for _, r in co.iterrows():
    i, j = L13.index(r.a), L13.index(r.b); Mphi[j, i] = r.phi; sig[j, i] = r.robust_sig
fig, ax = plt.subplots(figsize=(4.8, 4.2))
Mphi, sig = Mphi[1:, :-1], sig[1:, :-1]
im = ax.imshow(np.ma.masked_invalid(Mphi), cmap=DIV, norm=TwoSlopeNorm(0, -0.6, 0.6))
for i in range(k-1):
    for j in range(k-1):
        if not np.isnan(Mphi[i, j]):
            ax.text(j, i, f'{Mphi[i,j]:.2f}'.replace('0.', '.') + ('*' if sig[i, j] else ''), ha='center', va='center', fontsize=5.5,
                    color=INK, fontweight='bold' if sig[i, j] else 'normal')
ax.set_xticks(range(k-1), L13[:-1]); ax.set_yticks(range(k-1), L13[1:]); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.set_label('Phi coefficient', color=INK2); cb.outline.set_visible(False)
save(fig, 'fig_cooccurrence_phi')

# Fig D: matched ChatDev vs MetaGPT (same task, same model)
mc = pd.read_csv(f'{OUT}/T_matched_comparisons.csv', dtype={'label': str})
s = mc[mc.comparison.str.startswith('ChatDev vs MetaGPT')].set_index('label').loc[LABELS]
fig, ax = plt.subplots(figsize=(5.2, 4.0)); yy = np.arange(len(s))[::-1]
for y, (_, r) in zip(yy, s.iterrows()):
    ax.plot([r.rate_a*100, r.rate_b*100], [y, y], color='#cccccc', lw=2, zorder=1)
ax.scatter(s.rate_a*100, yy, s=36, color=ORANGE, edgecolor='white', lw=1, zorder=3, label='ChatDev')
ax.scatter(s.rate_b*100, yy, s=36, color=BLUE, edgecolor='white', lw=1, zorder=3, label='MetaGPT')
ax.set_yticks(yy, [SHORT[l] + (' *' if s.loc[l, 'q'] < .05 else '') for l in s.index])
ax.set_xlabel('Share of matched traces annotated (%)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlim(0, 70)
ax.legend(frameon=False, loc='lower right'); ax.tick_params(axis='y', length=0)
save(fig, 'fig_matched_chatdev_metagpt')

# Fig E: interaction graphs (mean words per trace on each directed link)
agg = pd.read_csv(f'{OUT}/T_link_loads.csv')
ABBR = {'Chief Executive Officer': 'CEO', 'Chief Product Officer': 'CPO', 'Chief Technology Officer': 'CTO', 'Programmer': 'Prog',
        'Code Reviewer': 'Rev', 'Counselor': 'Couns', 'Software Test Engineer': 'Test', 'Human': 'User', 'SimpleCoder': 'Coder',
        'SimpleTester': 'Tester', 'SimpleReviewer': 'Reviewer'}
POS_CD = {'CEO': (0, 1), 'CPO': (-1.1, .35), 'CTO': (1.1, .35), 'Couns': (0, 2.0), 'Prog': (.7, -.8), 'Rev': (-.6, -1.5), 'Test': (1.7, -1.4)}
POS_MG = {'User': (-1.6, 0), 'Coder': (-.5, 0), 'Tester': (.6, 0), 'Reviewer': (1.6, 0)}
def draw(ax, sub, pos, title, wmax):
    for _, r in sub.iterrows():
        a, b = ABBR[r.src], ABBR[r.dst]; (x1, y1), (x2, y2) = pos[a], pos[b]
        lw = 0.6 + 6 * np.sqrt(r.words_per_trace / wmax)
        rad = .25 if (r.dst, r.src) in set(zip(sub.src, sub.dst)) else 0
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=lw, color=BLUE, alpha=.75, shrinkA=13, shrinkB=13,
                    connectionstyle=f'arc3,rad={rad}', mutation_scale=8))
    for nme, (x, y) in pos.items():
        if any(ABBR[s_] == nme for s_ in set(sub.src) | set(sub.dst)):
            ax.scatter(x, y, s=520, color='white', edgecolor=INK2, lw=1, zorder=3); ax.text(x, y, nme, ha='center', va='center', fontsize=6.5, zorder=4)
    ax.set_title(title, fontsize=8, color=INK); ax.axis('off'); ax.set_aspect('equal')
panels = [('ChatDev', 'GPT-4o', POS_CD), ('ChatDev', 'Qwen', POS_CD), ('MetaGPT', 'GPT-4o', POS_MG), ('MetaGPT', 'Qwen', POS_MG)]
wmax = agg.words_per_trace.max()
net = json.load(open(f'{OUT}/key_numbers.json'))['net_desc']
fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.0), gridspec_kw={'height_ratios': [2.2, .9]})
for ax, (m, l, pos) in zip(axes.ravel(), panels):
    d = net[f'{m}|{l}']
    draw(ax, agg[(agg.mas == m) & (agg.llm == l)], pos, f'{m}, {l}\nmedian {d["messages"]:.0f} messages, {d["words"]:,.0f} words', wmax)
for ax in axes[0]:
    ax.set_xlim(-1.75, 2.25); ax.set_ylim(-1.95, 2.45)
for ax in axes[1]:
    ax.set_xlim(-2.1, 2.1); ax.set_ylim(-.6, .6)
fig.text(.5, .01, 'Arrow width ∝ √(mean words per trace on the link)', ha='center', color=INK2, fontsize=7)
save(fig, 'fig_interaction_graphs')

# Fig F: classifier comparison with CIs
ml = pd.read_csv(f'{OUT}/T_ml_summary.csv')
ml.loc[ml.model.str.startswith('Transformer'), ['features', 'model']] = ['enc', 'LR']
order = ['none', 'len', 'meta', 'enc', 'text', 'text+comm', 'text+comm+meta']
lab_ = {'enc': 'Frozen ModernBERT + LR', 'none': 'Majority rule', 'len': 'Length only', 'meta': 'Model identity only', 'text': 'TF-IDF text', 'text+comm': 'Text + communication',
        'text+comm+meta': 'Text + communication + model'}
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
for ax, met, ttl in zip(axes, ['micro_f1', 'macro_f1'], ['Micro-F1', 'Macro-F1']):
    for off, (mdl, col) in zip([-.13, .13], [('LR', BLUE), ('SVM', ORANGE)]):
        for i, f in enumerate(order):
            r = ml[(ml.features == f) & ((ml.model == mdl) | ((f == 'none') & (ml.model == 'Majority')))]
            if r.empty or (f == 'none' and mdl == 'SVM'): continue
            r = r.iloc[0]; yv = len(order) - 1 - i + (0 if f == 'none' else off)
            ax.errorbar(r[met + '_pooled'], yv, xerr=[[r[met + '_pooled'] - r[met + '_lo']], [r[met + '_hi'] - r[met + '_pooled']]],
                        fmt='o', ms=4.5, color=INK2 if f == 'none' else col, ecolor=INK2 if f == 'none' else col, elinewidth=1.2, capsize=0,
                        label=None if f == 'none' or i != 1 else ('Logistic regression' if mdl == 'LR' else 'Linear SVM'))
    ax.set_title(ttl, fontsize=8); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlim(0, .75)
axes[0].set_yticks(range(len(order)), [lab_[o] for o in order][::-1]); axes[0].tick_params(axis='y', length=0)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(.55, 1.08), fontsize=7)
save(fig, 'fig_classifier_comparison')
# Fig G: behavioural trust opinions per configuration
tr = pd.read_csv(f'{OUT}/T_trust_opinions.csv')
DORD = ['Task fidelity', 'Protocol reliability', 'Cooperation', 'Consistency', 'Verification diligence']
tr['cfg'] = tr.mas + ' / ' + tr.llm + ' / ' + tr.bench + ' (n=' + tr.n.astype(str) + ')'
cfgs = tr.drop_duplicates('cfg').sort_values(['mas', 'llm', 'bench']).cfg.tolist()
M = tr.pivot(index='cfg', columns='dimension', values='trust').loc[cfgs, DORD]
LO = tr.pivot(index='cfg', columns='dimension', values='lo').loc[cfgs, DORD]; HI = tr.pivot(index='cfg', columns='dimension', values='hi').loc[cfgs, DORD]
fig, ax = plt.subplots(figsize=(6.6, 5.2))
im = ax.imshow(M.values, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.values[i, j]
        ax.text(j, i, f'{v:.2f}\n[{LO.values[i,j]:.2f}–{HI.values[i,j]:.2f}]', ha='center', va='center', fontsize=5.6, color='#ffffff' if v > .55 else INK)
ax.set_xticks(range(len(DORD)), [d.replace(' ', '\n') for d in DORD]); ax.set_yticks(range(len(cfgs)), cfgs, fontsize=6.5)
ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]; ax.xaxis.tick_top()
cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02); cb.set_label('Behavioural trust assessment (expected value)', color=INK2); cb.outline.set_visible(False)
save(fig, 'fig_trust_opinions')
print('figures written')
