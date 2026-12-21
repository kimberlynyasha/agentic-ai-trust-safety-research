"""Parse MAST-Data (MAD_full_dataset.json) into a tidy table plus message lists.

Usage: python -I parse.py <MAD_full_dataset.json> <out_dir>
Writes: traces.pkl (one row per trace, with trajectory text and parsed messages)
"""
import json, re, sys, os, hashlib
import pandas as pd

LABELS = ['1.1','1.2','1.3','1.4','1.5','2.1','2.2','2.3','2.4','2.5','2.6','3.1','3.2','3.3']

def norm(s):
    return re.sub(r'\s+', ' ', s).strip().lower()

def task_text(mas, traj):
    if mas == 'MetaGPT':
        m = re.search(r'UserRequirement\s*\nCONTENT:\s*\n(.*?)\n-{10,}', traj, re.S)
        if m: return m.group(1)
    if mas == 'ChatDev':
        m = re.search(r'\*\*task_prompt\*\*:\s*(.*?)\n', traj)
        if m: return m.group(1)
    if mas in ('AG2', 'HyperAgent'):
        m = re.search(r'problem_statement:\s*(.*?)\n(?:other_data|\S)', traj, re.S)
        if m: return m.group(1)
    if mas == 'OpenManus':
        m = re.search(r'Read prompt from task.txt: (.*?)\n', traj)
        if m: return m.group(1)
    if mas == 'AppWorld':
        m = re.search(r'\*{5,} Task .*?\*{5,}\n(.*?)\n', traj)
        if m: return m.group(1)
    return None

MGPT_BLOCK = re.compile(r'\] NEW MESSAGES:\s*\n\s*\n(\w+):(.*?)(?=\n-{40,})', re.S)
def metagpt_messages(traj):
    msgs = [('Human', None, m) for m in []]
    out = []
    req = re.search(r'FROM: (\w+) TO: .*?CONTENT:\s*\n(.*?)\n-{10,}', traj, re.S)
    if req: out.append({'sender': req.group(1), 'text': req.group(2)})
    for m in MGPT_BLOCK.finditer(traj):
        out.append({'sender': m.group(1), 'text': m.group(2)})
    return out

CD_HEAD = re.compile(r'^\[[^\]]+ INFO\] ([^:\n]+): \*\*([^*\n]+?)<->([^*\n]+?) on : (\w+), turn (\d+)\*\*', re.M)
CD_LOGLINE = re.compile(r'^\[[^\]]+ (?:INFO|WARNING|ERROR)\]', re.M)
CD_USAGE = re.compile(r'prompt_tokens: (\d+)\s*\ncompletion_tokens: (\d+)')
def chatdev_messages(traj):
    out = []
    heads = list(CD_HEAD.finditer(traj))
    for h in heads:
        start = h.end()
        nxt = CD_LOGLINE.search(traj, start)
        body = traj[start: nxt.start() if nxt else len(traj)]
        spk, a, b = h.group(1).strip(), h.group(2).strip(), h.group(3).strip()
        recv = b if spk == a else a
        out.append({'sender': spk, 'receiver': recv, 'phase': h.group(4), 'text': body})
    return out

def main(src, outdir):
    d = json.load(open(src))
    rows = []
    for i, x in enumerate(d):
        traj = x['trace']['trajectory']
        ann = x['mast_annotation'] or {}
        r = {'row': i, 'mas': x['mas_name'], 'llm': x['llm_name'], 'bench': x['benchmark_name'],
             'trace_id': x['trace_id'], 'trace_key': x['trace'].get('key'), 'traj': traj,
             'traj_chars': len(traj)}
        for l in LABELS:
            v = ann.get(l)
            r['y'+l] = None if v is None else int(v)
        t = task_text(x['mas_name'], traj)
        r['task'] = norm(t) if t else None
        r['task_id'] = hashlib.md5((r['task'] or f"{r['mas']}|{r['bench']}|{r['trace_id']}").encode()).hexdigest()[:10]
        if x['mas_name'] == 'MetaGPT':
            r['msgs'] = metagpt_messages(traj)
        elif x['mas_name'] == 'ChatDev':
            r['msgs'] = chatdev_messages(traj)
            u = CD_USAGE.findall(traj)
            r['prompt_tokens'] = sum(int(a) for a, _ in u)
            r['completion_tokens'] = sum(int(b) for _, b in u)
            r['llm_calls'] = len(u)
        else:
            r['msgs'] = None
        rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    df.to_pickle(os.path.join(outdir, 'traces.pkl'))
    print(df.groupby(['mas', 'llm', 'bench']).size())
    print('task text found:', df.task.notna().groupby(df.mas).mean().round(3).to_dict())

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
