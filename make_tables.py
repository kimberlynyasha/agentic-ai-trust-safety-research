"""Write LaTeX table bodies and number macros from the analysis outputs, so every number
in the manuscript comes straight from the code."""
import json, numpy as np, pandas as pd, os
from common import *
G = os.path.join(OUT, 'latex_tables'); os.makedirs(G, exist_ok=True)
K = json.load(open(f'{OUT}/key_numbers.json'))
def f(x, d=2):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'
def pct(x, d=0): return f'{100*x:.{d}f}'
def q(x):
    return '$<$0.001' if x < 0.001 else f'{x:.3f}'
def comma(x): return f'{int(round(x)):,}'
def esc(s): return s.replace("'", "'").replace('&', '\\&').replace('_', '\\_')
def write(name, s): open(os.path.join(G, name), 'w').write(s)

# ---------------- number macros ----------------
mac = {}
mac['NRaw'] = comma(K['n_raw']); mac['NLab'] = comma(K['n_labelled']); mac['NDedup'] = comma(K['n_dedup'])
mac['NDupRemoved'] = str(K['n_dup_rows_removed']); mac['NDupGroups'] = str(K['dup_groups']); mac['NDupPairs'] = str(K['dup_pairs'])
mac['DupIdentPct'] = pct(K['dup_groups_identical_frac']); mac['DupKappa'] = f(K['dup_pooled_kappa']); mac['DupAgree'] = pct(K['dup_pooled_agreement'])
mac['DupHamming'] = f(K['dup_mean_hamming'], 1)
dc = K['dup_by_cfg']; mac['DupKappaChatDevCL'] = f(dc['ChatDev|CodeLlama']['kappa']); mac['DupKappaMagentic'] = f(dc['Magentic|GPT-4o']['kappa'])
mac['DupHamChatDevCL'] = f(dc['ChatDev|CodeLlama']['mean_hamming'], 1); mac['DupHamMagentic'] = f(dc['Magentic|GPT-4o']['mean_hamming'], 1)
mac['NMgpt'] = str(K['mgpt_n']); mac['NMgptTasks'] = str(K['mgpt_tasks'])
mac['CoPairs'] = str(K['co_pairs']); mac['CoSigNaive'] = str(K['co_sig_fisher_naive']); mac['CoSigCMH'] = str(K['co_sig_cmh'])
mac['CoSigRobust'] = str(K['co_sig_robust']); mac['CoSigRobustPos'] = str(K['co_sig_robust_pos']); mac['CoSigRobustNeg'] = str(K['co_sig_robust_neg'])
c = K['co_3.2_3.3']; mac['CoTTObs'] = str(int(c['observed'])); mac['CoTTExp'] = f(c['expected'], 1); mac['CoTTPhi'] = f(c['phi'])
mac['CoTTPhiLo'] = f(c['phi_lo']); mac['CoTTPhiHi'] = f(c['phi_hi']); mac['CoTTLift'] = f(c['lift'])
c = K['co_2.5_3.2']; mac['CoFTObs'] = str(int(c['observed'])); mac['CoFTExp'] = f(c['expected'], 1); mac['CoFTPhiLo'] = f(c['phi_lo']); mac['CoFTPhiHi'] = f(c['phi_hi']); mac['CoFTq'] = q(c['cmh_q'])
c = K['co_1.5_2.3']; mac['CoFiveThreePhi'] = f(c['phi']); mac['CoFiveThreeMH'] = f(c['mh_or']); mac['CoFiveThreeq'] = q(c['cmh_q'])
c = K['co_1.1_1.5']; mac['CoOneFivePhi'] = f(c['phi']); mac['CoOneFiveMH'] = f(c['mh_or']); mac['CoOneFiveq'] = q(c['cmh_q'])
mac['LenSigMW'] = str(K['len_sig_mw']); mac['LenSigUnadj'] = str(K['len_sig_unadj']); mac['LenSigAdj'] = str(K['len_sig_adj']); mac['LenSigCoder'] = str(K['len_sig_coder_adj'])
l5 = K['len_1.5']; mac['LenFiveUnadj'] = f(l5['unadj_or'], 1); mac['LenFiveAdj'] = f(l5['adj_or'], 1); mac['LenFiveAdjLo'] = f(l5['adj_lo'], 1); mac['LenFiveAdjHi'] = f(l5['adj_hi'], 1)
mac['LenFiveMedPos'] = comma(l5['median_pos']); mac['LenFiveMedNeg'] = comma(l5['median_neg'])
md = K['mgpt_total_words_median_by_llm']
for k_, v in md.items(): mac['MgptWords' + k_.replace('-', '').replace('4o', 'Fouro')] = comma(v)
fw = K['match_fw']; mac['MatchPairs'] = str(fw['n_pairs']); mac['MatchBurdenCD'] = f(fw['burden_a']); mac['MatchBurdenMG'] = f(fw['burden_b'])
mac['MatchBurdenP'] = q(fw['wilcoxon_p'])
mac['MatchSigFW'] = str(K['match_sig::ChatDev vs MetaGPT (same model, benchmark, task)'])
mac['MatchSigGC'] = str(K['match_sig::MetaGPT: GPT-4o vs Claude (ProgramDev)']); mac['MatchSigQC'] = str(K['match_sig::MetaGPT: Qwen vs CodeLlama (ProgramDev-v2)'])
mac['MatchPairsGCFourO'] = str(K['match_pairs_GPT-4o']); mac['MatchPairsCL'] = str(K['match_pairs_CodeLlama']); mac['MatchPairsQwen'] = str(K['match_pairs_Qwen'])
mac['MatchQCBurdenQ'] = f(K['match_model_qc']['burden_a']); mac['MatchQCBurdenC'] = f(K['match_model_qc']['burden_b'])
mac['MatchGCBurdenG'] = f(K['match_model_gc']['burden_a']); mac['MatchGCBurdenC'] = f(K['match_model_gc']['burden_b']); mac['MatchGCPairs'] = str(K['match_model_gc']['n_pairs'])
mac['SensPairs'] = str(K['sens_noCodeLlama_pairs']); mac['SensSig'] = str(K['sens_noCodeLlama_sig'])
mac['NetPairs'] = str(K['net_matched_pairs']); mac['NetWordsRatio'] = f(K['net_words_ratio_median'], 1)
wr = K['net_words_ratio_by_llm']; mac['NetWordsRatioFourO'] = f(wr['GPT-4o'], 1); mac['NetWordsRatioQwen'] = f(wr['Qwen'], 1); mac['NetWordsRatioCL'] = f(wr['CodeLlama'], 1)
mr = K['net_msgs_ratio_by_llm']; mac['NetMsgsRatioFourO'] = f(mr['GPT-4o'], 1); mac['NetMsgsRatioOpen'] = f(mr['Qwen'], 1)
mac['NetOverhead'] = f(K['net_gpt4o_overhead_median']); mac['NetOverheadLo'] = f(K['net_gpt4o_overhead_iqr'][0]); mac['NetOverheadHi'] = f(K['net_gpt4o_overhead_iqr'][1])
mac['NetAssocTests'] = str(K['net_assoc_tests']); mac['NetAssocSig'] = str(K['net_assoc_sig']); mac['NetOverheadSig'] = str(K['net_overhead_sig'])
st = K['net_storm_15_rate']; mac['StormFiveRate'] = pct(st['True']); mac['NoStormFiveRate'] = f(100*st['False'], 1)
nb = K['net_burden_log2msgs']; mac['NetBurdenB'] = f(nb['b']); mac['NetBurdenLo'] = f(nb['lo']); mac['NetBurdenHi'] = f(nb['hi']); mac['NetBurdenP'] = q(nb['p'])
mac['MLTasks'] = str(K['ml_tasks']); mac['MLN'] = str(K['ml_n'])
ml = pd.read_csv(f'{OUT}/T_ml_summary.csv')
def row(m, feat): return ml[(ml.model == m) & (ml.features == feat)].iloc[0]
r = row('LR', 'text+comm+meta'); mac['LRFullMicro'] = f(r.micro_f1_pooled, 3); mac['LRFullMicroLo'] = f(r.micro_f1_lo, 3); mac['LRFullMicroHi'] = f(r.micro_f1_hi, 3); mac['LRFullMacro'] = f(r.macro_f1_pooled, 3)
mac['LRFullP'] = f(r.micro_p_mean); mac['LRFullR'] = f(r.micro_r_mean)
r = row('SVM', 'text+comm+meta'); mac['SVMFullMicro'] = f(r.micro_f1_pooled, 3); mac['SVMFullMacro'] = f(r.macro_f1_pooled, 3)
r = row('LR', 'meta'); mac['LRMetaMicro'] = f(r.micro_f1_pooled, 3); mac['LRMetaMacro'] = f(r.macro_f1_pooled, 3)
r = row('LR', 'len'); mac['LRLenMicro'] = f(r.micro_f1_pooled, 3); mac['LRLenMacro'] = f(r.macro_f1_pooled, 3)
r = row('Majority', 'none'); mac['MajMicro'] = f(r.micro_f1_pooled, 3); mac['MajMacro'] = f(r.macro_f1_pooled, 3); mac['MajP'] = f(r.micro_p_mean)
pp = K['ml_paired']
def ci(k): return f"${f(pp[k]['diff'],3)}$ [${f(pp[k]['lo'],3)}$, ${f(pp[k]['hi'],3)}$]"
mac['DiffLRSVMMicro'] = ci('LR_vs_SVM_full::micro_f1'); mac['DiffLRSVMMacro'] = ci('LR_vs_SVM_full::macro_f1')
mac['DiffLRMetaMicro'] = ci('LR_full_vs_meta_only::micro_f1'); mac['DiffLRMetaMacro'] = ci('LR_full_vs_meta_only::macro_f1')
mac['DiffLRNoMetaMicro'] = ci('LR_full_vs_nometa::micro_f1'); mac['DiffLRLenMicro'] = ci('LR_full_vs_len_only::micro_f1')
mac['AlwaysTTP'] = f(K['ml_always_32_33']['micro_p'], 4)
xf = pd.read_csv(f'{OUT}/T_ml_transfer.csv')
def x(d, m): return xf[(xf.direction == d) & (xf.model == m)].iloc[0]
mac['XferAMicroLR'] = f(x('ProgramDev->ProgramDev-v2', 'LR').micro_f1); mac['XferAMicroMaj'] = f(x('ProgramDev->ProgramDev-v2', 'Majority').micro_f1)
mac['XferBMicroLR'] = f(x('ProgramDev-v2->ProgramDev', 'LR').micro_f1); mac['XferBMicroMaj'] = f(x('ProgramDev-v2->ProgramDev', 'Majority').micro_f1)
nm_ = pd.read_csv(f'{OUT}/D_network_metrics.csv'); cdm = nm_[nm_.mas == 'ChatDev']
storm = cdm.max_phase_msgs >= 20; y15 = cdm['y1.5'] == 1
mac['StormN'] = str(int(storm.sum())); mac['StormPrec'] = f((storm & y15).sum() / storm.sum()); mac['StormRec'] = f((storm & y15).sum() / y15.sum())
mac['StormFivePos'] = str(int(y15.sum())); mac['StormCDN'] = str(len(cdm))
mac['CDFourOFive'] = str(int(cdm[cdm.llm == 'GPT-4o']['y1.5'].sum()))
mac['LenFiftyTwoUnadj'] = str(K['len52_sig_unadj']); mac['LenFiftyTwoAdj'] = str(K['len52_sig_adj']); mac['FWPairsSig'] = str(K['fwpairs_sig'])
dm = K['dedup_by_mas']
for k_, v in dm.items(): mac['Dedup' + k_] = str(v)

# ---------------- trust, safety, ethics ----------------
mac['TrustSigFW'] = str(K['trust_matched_sig::ChatDev vs MetaGPT']); mac['TrustSigQC'] = str(K['trust_matched_sig::MetaGPT: Qwen vs CodeLlama'])
mac['TrustSigGC'] = str(K['trust_matched_sig::MetaGPT: GPT-4o vs Claude'])
mac['TrustNoiseRange'] = f(K['trust_noise_cl_max_range']); mac['TrustNoisePost'] = f(K['trust_noise_cl_postwidth']); mac['TrustNoiseDim'] = K['trust_noise_cl_dim'].lower()
tn = pd.read_csv(f'{OUT}/T_trust_label_noise.csv'); r_ = tn[(tn.mas == 'ChatDev') & (tn.llm == 'CodeLlama') & (tn.dimension == K['trust_noise_cl_dim'])].iloc[0]
mac['TrustNoiseMin'] = f(r_.label_min); mac['TrustNoiseMax'] = f(r_.label_max)
rm = tn[(tn.mas == 'Magentic')].label_range.max(); mac['TrustNoiseMagMax'] = f(rm)
mac['TrustOverallMin'] = f(K['trust_overall_range'][0]); mac['TrustOverallMax'] = f(K['trust_overall_range'][1])
mac['EscapeCD'] = pct(K['safety_escape_cd']); mac['EscapeMG'] = pct(K['safety_escape_mg']); mac['EscapeP'] = q(K['safety_escape_p'])
mac['EscapeOverall'] = pct(K['safety_escape_overall']); mac['EscapeGivenFail'] = pct(K['safety_escape_given_fail_overall'])
mac['StormWordsRatio'] = f(K['safety_storm_words_ratio'], 1); mac['StormExcessWords'] = comma(K['safety_storm_excess_words_median'])
mac['PrivUserPathTraces'] = str(K['priv_user_path_traces']); mac['PrivUserPathPct'] = pct(K['priv_user_path_frac']); mac['PrivUsers'] = str(K['priv_distinct_usernames'])
mac['PrivEmailTraces'] = str(K['priv_email_traces']); mac['PrivKeyTraces'] = str(K['priv_key_traces'])
ac = K['acct_scores']; mac['AcctChatDev'] = str(ac['ChatDev']); mac['AcctOpenManus'] = str(ac['OpenManus']); mac['AcctMetaGPT'] = str(ac['MetaGPT'])
tm = pd.read_csv(f'{OUT}/T_trust_matched.csv'); s = ''
DORD = ['Task fidelity', 'Protocol reliability', 'Cooperation', 'Consistency', 'Verification diligence']
for d in DORD:
    cells = []
    for c in ['ChatDev vs MetaGPT', 'MetaGPT: GPT-4o vs Claude', 'MetaGPT: Qwen vs CodeLlama']:
        r = tm[(tm.comparison == c) & (tm.dimension == d)].iloc[0]
        cells.append(f'{f(r.trust_a)} / {f(r.trust_b)} & {q(r.q)}')
    s += f'{d} & ' + ' & '.join(cells) + ' \\\\\n'
write('tab_trust_matched.tex', s)
tr = pd.read_csv(f'{OUT}/T_trust_opinions.csv'); s = ''
for (mas, llm, bench), g in tr.groupby(['mas', 'llm', 'bench']):
    g = g.set_index('dimension').loc[DORD]
    s += f'{mas} & {llm} & {bench} & {g.n.iloc[0]} & ' + ' & '.join(f'{f(r.trust)} [{f(r.lo)}, {f(r.hi)}]' for _, r in g.iterrows()) + ' \\\\\n'
write('stab_trust.tex', s)
A = pd.read_csv(f'{OUT}/T_accountability.csv'); s = ''
for _, r in A.iterrows():
    cells = ' & '.join(('\\checkmark' if r[c] >= .9 else ('(' + pct(r[c]) + '\\%)' if r[c] > 0 else '--')) for c in ['sender', 'receiver', 'timestamp', 'step', 'model', 'tokens'])
    s += f'{r.framework} & {cells} & {r.score} \\\\\n'
write('tab_accountability.tex', s)
P_ = pd.read_csv(f'{OUT}/T_privacy_exposure.csv'); s = ''
for _, r in P_.iterrows():
    s += f"{r.framework} & {r.traces} & {r['Local user path']} & {r['E-mail address (non-placeholder)']} & {r['API-key-like string (non-placeholder)']} \\\\\n"
s += '\\midrule\n' + f"Total & {P_.traces.sum():,} & {P_['Local user path'].sum()} & {P_['E-mail address (non-placeholder)'].sum()} & {P_['API-key-like string (non-placeholder)'].sum()} \\\\\n"
write('tab_privacy.tex', s)
S_ = pd.read_csv(f'{OUT}/T_safety_escape.csv'); G_ = pd.read_csv(f'{OUT}/D_network_metrics.csv')
storm = G_[G_.mas == 'ChatDev'].assign(st=lambda x: x.max_phase_msgs >= 20).groupby('llm').st.mean()
s = ''
for _, r in S_.iterrows():
    st = pct(storm[r.llm]) if r.mas == 'ChatDev' else '--'
    s += f'{r.mas} & {r.llm} & {r.bench} & {r.n} & {pct(r.nonver)} & {pct(r.escape_given_fail)} & {pct(r.premature)} & {st} \\\\\n'
write('tab_safety.tex', s)

tfk = [k for k in K if k.startswith('tf_paired::')]
if tfk:
    tr_ = ml[ml.model.str.startswith('Transformer')].iloc[0]
    mac['TFMicro'] = f(tr_.micro_f1_pooled, 3); mac['TFMicroLo'] = f(tr_.micro_f1_lo, 3); mac['TFMicroHi'] = f(tr_.micro_f1_hi, 3)
    mac['TFMacro'] = f(tr_.macro_f1_pooled, 3); mac['TFMacroLo'] = f(tr_.macro_f1_lo, 3); mac['TFMacroHi'] = f(tr_.macro_f1_hi, 3)
    mac['TFMicroMean'] = f(tr_.micro_f1_mean, 3)
    def tci(k):
        v = K[k]; return f"${f(v['diff'],3)}$ [${f(v['lo'],3)}$, ${f(v['hi'],3)}$]"
    base = 'tf_paired::Transformer-emb+LR::vs::'
    mac['DiffTFFullMicro'] = tci(base + 'LR|text+comm+meta|rep0::micro_f1'); mac['DiffTFFullMacro'] = tci(base + 'LR|text+comm+meta|rep0::macro_f1')
    mac['DiffTFMetaMicro'] = tci(base + 'LR|meta|rep0::micro_f1'); mac['DiffTFMetaMacro'] = tci(base + 'LR|meta|rep0::macro_f1')

ag = pd.read_csv(f'{OUT}/T_aggregation_check.csv')
write('stab_aggregation.tex', ''.join(f"{r.system} & {f(r.micro_f1_foldmean,3)} & {f(r.micro_f1_repmean,3)} & {f(r.micro_f1_rep0,3)} & {f(r.macro_f1_foldmean,3)} & {f(r.macro_f1_repmean,3)} & {f(r.macro_f1_rep0,3)} \\\\\n" for _, r in ag.iterrows()))

import re as _re
DIG={'0':'Zero','1':'One','2':'Two','3':'Three','4':'Four','5':'Five','6':'Six','7':'Seven','8':'Eight','9':'Nine'}
mac={_re.sub(r'\d', lambda m: DIG[m.group()], k).replace('-',''): v for k, v in mac.items()}
write('numbers.tex', '% Generated by src/make_tables.py -- do not edit by hand\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))

# ---------------- Table: accounting ----------------
acc = pd.read_csv(f'{OUT}/T_accounting.csv')
s = ''
for _, r in acc.iterrows():
    s += f'{r.mas} & {r.llm} & {r.bench} & {r.raw} & {r.labelled} & {r.labelled_unique} & {r.distinct_tasks} \\\\\n'
s += '\\midrule\n' + f'Total & & & {acc.raw.sum():,} & {acc.labelled.sum():,} & {acc.labelled_unique.sum():,} & \\\\\n'
write('tab_accounting.tex', s)

# ---------------- Table: annotation consistency ----------------
jc = pd.read_csv(f'{OUT}/T_judge_consistency.csv', dtype={'label': str})
s = ''.join(f'{r.label} & {NAMES[r.label]} & {pct(r.pos_rate)} & {pct(r.agreement)} & {f(r.kappa)} \\\\\n' for _, r in jc.iterrows())
write('tab_consistency.tex', s)

# ---------------- Table: key co-occurrence pairs ----------------
co = pd.read_csv(f'{OUT}/T_cooccurrence_metagpt.csv', dtype={'a': str, 'b': str})
key = [('1.5','2.3'), ('1.1','1.5'), ('1.1','2.3'), ('1.3','1.5'), ('2.5','3.2'), ('1.3','2.5'), ('3.2','3.3')]
s = ''
for a, b in key:
    r = co[(co.a == a) & (co.b == b)].iloc[0]
    s += f'{a}--{b} & {r.observed} & {f(r.expected,1)} & {f(r.lift)} & {f(r.phi)} [{f(r.phi_lo)}, {f(r.phi_hi)}] & {q(r.fisher_q)} & {f(r.mh_or)} & {q(r.cmh_q)} \\\\\n'
write('tab_cooccurrence_key.tex', s)
s = ''
for _, r in co.iterrows():
    s += f'{r.a}--{r.b} & {r.n_a} & {r.n_b} & {r.observed} & {f(r.expected,1)} & {f(r.lift)} [{f(r.lift_lo)}, {f(r.lift_hi)}] & {f(r.phi)} [{f(r.phi_lo)}, {f(r.phi_hi)}] & {q(r.fisher_q)} & {f(r.mh_or)} & {q(r.cmh_q)} & {"yes" if r.robust_sig else ""} \\\\\n'
write('stab_cooccurrence_all.tex', s)

# ---------------- Table: matched comparisons ----------------
mc = pd.read_csv(f'{OUT}/T_matched_comparisons.csv', dtype={'label': str})
A = mc[mc.comparison.str.startswith('ChatDev vs MetaGPT')].set_index('label')
B = mc[mc.comparison.str.startswith('MetaGPT: Qwen')].set_index('label')
C2 = mc[mc.comparison.str.startswith('MetaGPT: GPT-4o vs Claude')].set_index('label')
sens = pd.read_csv(f'{OUT}/T_matched_sensitivity_noCodeLlama.csv', dtype={'label': str}).set_index('label')
s = ''
for l in LABELS:
    a, b, c_ = A.loc[l], B.loc[l], C2.loc[l]
    s += f'{l} & {pct(a.rate_a)} & {pct(a.rate_b)} & {a.a_only}/{a.b_only} & {q(a.q)} & {q(sens.loc[l, "q"])} & {pct(c_.rate_a)}/{pct(c_.rate_b)} & {q(c_.q)} & {pct(b.rate_a)}/{pct(b.rate_b)} & {q(b.q)} \\\\\n'
write('tab_matched.tex', s)
s = ''
for _, r in mc[~mc.comparison.str.startswith('OpenManus')].iterrows():
    s += f'{esc(r.comparison)} & {r.label} & {pct(r.rate_a)} & {pct(r.rate_b)} & {r.a_only} & {r.b_only} & {f(r.or_matched)} & {q(r.q)} \\\\\n'
write('stab_matched_all.tex', s)

# ---------------- Table: network descriptive ----------------
nd = pd.read_csv(f'{OUT}/T_network_descriptive.csv')
s = ''
for _, r in nd.iterrows():
    s += (f'{r.mas} & {r.llm} & {r.traces} & {int(r.agents)} & {int(r.links)} & {int(r.messages)} & {comma(r.words)} & {comma(r.words_per_msg)} & '
          f'{f(r.reciprocity)} & {f(r.link_gini)} & {f(r.max_link_share)} & {"--" if np.isnan(r.max_phase_msgs) else int(r.max_phase_msgs)} & {f(r.burden)} \\\\\n')
write('tab_network.tex', s)

# ---------------- Table: length association ----------------
lt = pd.read_csv(f'{OUT}/T_length_controlled.csv', dtype={'label': str})
s = ''
for _, r in lt.iterrows():
    s += (f'{r.label} & {r.n_pos} & {comma(r.median_pos)} & {comma(r.median_neg)} & {f(r.mw_rbc)} & {f(r.unadj_or)} & {q(r.unadj_q)} & '
          f'{f(r.adj_or)} [{f(r.adj_lo)}, {f(r.adj_hi)}] & {q(r.adj_q)} & {f(r.coder_adj_or)} & {q(r.coder_adj_q)} \\\\\n')
write('tab_length.tex', s)

# ---------------- Table: classification ----------------
names = {'none': 'Majority rule', 'len': 'Length only', 'meta': 'Model identity only', 'text': 'TF-IDF text',
         'text+comm': 'Text + communication', 'text+comm+meta': 'Text + communication + model'}
s = ''
for feat in ['none', 'len', 'meta', 'text', 'text+comm', 'text+comm+meta']:
    for m in (['Majority'] if feat == 'none' else ['LR', 'SVM']):
        r = row(m, feat)
        pr = f'{f(r.micro_prauc_mean)} & {f(r.macro_prauc_mean)}' if not np.isnan(r.get('micro_prauc_mean', np.nan)) else '-- & --'
        s += (f'{names[feat]} & {"--" if m == "Majority" else m} & {f(r.micro_p_mean)} & {f(r.micro_r_mean)} & '
              f'{f(r.micro_f1_pooled,3)} [{f(r.micro_f1_lo,3)}, {f(r.micro_f1_hi,3)}] & {f(r.micro_f1_sd,3)} & '
              f'{f(r.macro_f1_pooled,3)} [{f(r.macro_f1_lo,3)}, {f(r.macro_f1_hi,3)}] & {pr} \\\\\n')
for _, r in ml[ml.model.str.startswith('Transformer')].iterrows():
    pr = f'{f(r.micro_prauc_mean)} & {f(r.macro_prauc_mean)}'
    s += (f'Frozen {r.features.replace("encoder:", "")} & {"LR on embeddings" if "emb" in r.model else "fine-tuned"} & {f(r.micro_p_mean)} & {f(r.micro_r_mean)} & '
          f'{f(r.micro_f1_pooled,3)} [{f(r.micro_f1_lo,3)}, {f(r.micro_f1_hi,3)}] & {f(r.micro_f1_sd,3)} & '
          f'{f(r.macro_f1_pooled,3)} [{f(r.macro_f1_lo,3)}, {f(r.macro_f1_hi,3)}] & {pr} \\\\\n')
write('tab_ml.tex', s)
s = ''
for _, r in xf.iterrows():
    s += f'{ {"ProgramDev->ProgramDev-v2": "PD $\\rightarrow$ PD-v2", "ProgramDev-v2->ProgramDev": "PD-v2 $\\rightarrow$ PD"}[r.direction]} & {"--" if r.model == "Majority" else r.model} & {r.n_train} & {r.n_test} & {f(r.micro_p)} & {f(r.micro_r)} & {f(r.micro_f1)} & {f(r.macro_f1)} \\\\\n'
write('tab_transfer.tex', s)
pl = pd.read_csv(f'{OUT}/T_ml_per_label.csv', dtype={'label': str})
s = ''.join(f'{r.model} & {r.label} & {r.positives} & {r.TP} & {r.FP} & {r.FN} & {r.TN} & {f(r.precision)} & {f(r.recall)} & {f(r.f1)} & {f(r.pr_auc)} \\\\\n' for _, r in pl.iterrows())
write('stab_ml_per_label.tex', s)

# ---------------- supplementary tables ----------------
rt = pd.read_csv(f'{OUT}/T_rates_by_framework.csv', dtype={'label': str})
s = ''
for l in LABELS:
    cells = [f'{pct(r.rate)} ({pct(r.lo)}--{pct(r.hi)})' for _, r in rt[rt.label == l].set_index('framework').loc[FW_ORDER].iterrows()]
    s += f'{l} & ' + ' & '.join(cells) + ' \\\\\n'
write('stab_rates.tex', s)
na = pd.read_csv(f'{OUT}/T_network_failure_assoc.csv', dtype={'label': str})
mn = {'log2_msgs': 'log$_2$ messages', 'log2_words': 'log$_2$ words', 'link_gini': 'link-load Gini (z)', 'reciprocity': 'reciprocity (z)', 'log2_phase': 'log$_2$ longest phase'}
s = ''.join(f'{r.label} & {mn[r.metric]} & {r.n_pos} & {f(r["or"])} [{f(r.lo)}, {f(r.hi)}] & {q(r.q)} \\\\\n' for _, r in na.iterrows())
write('stab_network_assoc.tex', s)
ch = pd.read_csv(f'{OUT}/T_pooled_chi2_descriptive.csv', dtype={'label': str})
s = ''.join(f'{r.label} & {f(r.chi2,1)} & {f(r.cramers_v)} & {q(r.q)} \\\\\n' for _, r in ch.iterrows())
write('stab_chi2.tex', s)
ov = pd.read_csv(f'{OUT}/T_gpt4o_overhead.csv', dtype={'label': str})
s = ''.join(f'{r.label} & {r.n_pos} & {f(r.med_pos)} & {f(r.med_neg)} & {q(r.q)} \\\\\n' for _, r in ov.iterrows())
write('stab_overhead.tex', s)
print('wrote', sorted(os.listdir(G)))
