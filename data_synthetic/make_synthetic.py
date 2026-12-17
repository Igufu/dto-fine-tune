"""Synthetic Direct Object training data, written to data_synthetic/.

  object_swap.jsonl     real *training* statements (splits.statement_splits) with
                        each object replaced by another training object that
                        followed the same word ("la", "el", "los", ...), so
                        article agreement mostly holds. Labels carry over.
  object_written.jsonl  object_written.txt (statements written in the decree's
                        style, {{...}} marking objects) as tokens and tags.

Every row has "source": the real statement it came from, or "written".
train_object_aug.py keeps a swap row only if its source is still in the training
split and a written row only if it is not a near-copy of a val/test statement,
so rerun this after build_datasets.py whenever labeled_data changes.

    python data_synthetic/make_synthetic.py [--variants 1] [--seed 42]
"""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from build_datasets import tags_for, tokenize  # noqa: E402
from splits import statement_splits  # noqa: E402

B, I = 1, 2
# a replacement must have followed the same one of these words; otherwise any
# object that did not follow one of them
DETERMINERS = {'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 'del', 'al',
               'su', 'sus', 'este', 'esta', 'estos', 'estas'}


def spans(tags):
    out, start = [], None
    for i, t in enumerate(list(tags) + [0]):
        if t == B or (t == I and start is None):
            if start is not None:
                out.append((start, i))
            start = i
        elif t != I:
            if start is not None:
                out.append((start, i))
            start = None
    return out


def context(tokens, s):
    prev = tokens[s - 1].lower() if s else ''
    return prev if prev in DETERMINERS else '*'


def swap_rows(train_rows, variants, rng):
    inventory = {}
    for r in train_rows:
        for s, e in spans(r['ner_tags']):
            inventory.setdefault(context(r['tokens'], s), []).append(r['tokens'][s:e])
    out = []
    for r in train_rows:
        found = spans(r['ner_tags'])
        if not found:
            continue
        for _ in range(variants):
            tokens, tags, changed, last = [], [], False, 0
            for s, e in found:
                tokens += r['tokens'][last:s]
                tags += r['ner_tags'][last:s]
                pool = [c for c in inventory.get(context(r['tokens'], s), [])
                        if c != r['tokens'][s:e]]
                new = rng.choice(pool) if pool else r['tokens'][s:e]
                changed |= bool(pool)
                tokens += new
                tags += [B] + [I] * (len(new) - 1)
                last = e
            tokens += r['tokens'][last:]
            tags += r['ner_tags'][last:]
            if changed:
                out.append({'tokens': tokens, 'ner_tags': tags, 'source': ' '.join(r['tokens'])})
    return out


def written_rows(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            text, marked, pos = '', [], 0
            for m in re.finditer(r'\{\{(.+?)\}\}', line):
                text += line[pos:m.start()]
                marked.append((len(text), len(text) + len(m.group(1))))
                text += m.group(1)
                pos = m.end()
            text += line[pos:]
            toks = tokenize(text)
            out.append({'tokens': [text[s:e] for s, e in toks],
                        'ner_tags': tags_for(toks, marked), 'source': 'written'})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', type=int, default=1, help='swapped copies per training statement')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    assign = statement_splits(os.path.join(ROOT, 'labeled_data'))
    with open(os.path.join(ROOT, 'labeled_data', 'object.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(l) for l in f]
    train = [r for r in rows if assign[' '.join(r['tokens'])] == 'train']

    swapped = swap_rows(train, args.variants, random.Random(args.seed))
    written = written_rows(os.path.join(HERE, 'object_written.txt'))
    for name, data in (('object_swap', swapped), ('object_written', written)):
        with open(os.path.join(HERE, f'{name}.jsonl'), 'w', encoding='utf-8', newline='\n') as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        n_spans = sum(r['ner_tags'].count(B) for r in data)
        print(f'{name}: {len(data)} statements, {n_spans} objects -> data_synthetic/{name}.jsonl')
    print(f'(real training statements for object: {len(train)})')


if __name__ == '__main__':
    main()
