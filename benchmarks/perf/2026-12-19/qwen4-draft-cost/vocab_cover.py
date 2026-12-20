"""How much of Qwen4's own omp output a frequency-ranked draft vocabulary covers (issue #70).

Token counts of every assistant text, thinking and tool-call argument in the archived Qwen4 omp
sessions, split by instance: the ranking from one half, the coverage on the other; and the lowest
token ids (BPE merge order) as a ranking that needs no corpus.   python vocab_cover.py  (repo root)
"""
import collections
import glob
import json
import os
import random
from tokenizers import Tokenizer
snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/'))[0]
tok = Tokenizer.from_file(snap + 'tokenizer.json')
by_inst = collections.defaultdict(list)
for p in glob.glob('evals/swebench/runs/qwen4-*/sessions/*/*.jsonl'):
    inst = p.split('/')[-2]
    for line in open(p, errors='replace'):
        try: r = json.loads(line)
        except Exception: continue
        m = r.get('message')
        if not (isinstance(m, dict) and m.get('role') == 'assistant'): continue
        for b in m.get('content') or []:
            if not isinstance(b, dict): continue
            t = b.get('type')
            if t == 'text': by_inst[inst].append(b.get('text') or '')
            elif t == 'thinking': by_inst[inst].append(b.get('thinking') or '')
            elif t == 'toolCall': by_inst[inst].append(json.dumps(b.get('arguments') or {}, ensure_ascii=False))
insts = sorted(by_inst); random.Random(0).shuffle(insts)
half = len(insts) // 2
def count(names):
    c = collections.Counter()
    for n in names:
        for t in by_inst[n]:
            if t: c.update(tok.encode(t, add_special_tokens=False).ids)
    return c
train, test = count(insts[:half]), count(insts[half:])
print('instances', len(insts), 'train tokens', sum(train.values()), 'test tokens', sum(test.values()), 'distinct train', len(train))
ranked = [t for t, _ in train.most_common()]
tot = sum(test.values())
for n in (4096, 8192, 16384, 32768, 65536):
    s = set(ranked[:n])
    print(f'top {n}: covers {100*sum(v for t,v in test.items() if t in s)/tot:.3f}% of held-out tokens (train has {min(n,len(ranked))} ranked)')
# BPE-rank subset: the lowest ids
for n in (32768, 65536):
    print(f'ids < {n}: covers {100*sum(v for t,v in test.items() if t < n)/tot:.3f}%')
