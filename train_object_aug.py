"""Direct Object tagger: which training data helps?

Trains the object model on each training set below and scores all of them on the
same real validation and test statements (labeled_data/object.jsonl, split by
splits.statement_splits, as train.py does). Synthetic rows only ever train.

  original           data_original/object.jsonl: the .ann-based lines from before
                     the switch to the CSV, minus any line containing a val/test
                     statement. Its labels follow the old .ann conventions, so it
                     is scored against labels it was not built to match.
  real               the CSV training statements (what train.py uses)
  real+swap          + data_synthetic/object_swap.jsonl
  real+written       + data_synthetic/object_written.jsonl
  real+swap+written  + both

Same model and settings as train.py: RoBERTalex, lr 2e-5, 20 epochs, batch 8,
sqrt class weights, best epoch by val F1, strict seqeval F1 at word level.

    python data_synthetic/make_synthetic.py      # first, after build_datasets.py
    python train_object_aug.py                   # every condition, seed 42
    python train_object_aug.py --conditions real real+swap --seeds 42 43 44
"""
import argparse
import gc
import json
import os
import shutil
import tempfile

import numpy as np

from splits import _near, statement_splits
from weighting import WeightedTrainer, class_weights

NAMES = ['O', 'B-DOBJ', 'I-DOBJ']
B, I = 1, 2
SOURCES = {
    'original': 'data_original/object.jsonl',
    'real': 'labeled_data/object.jsonl',
    'swap': 'data_synthetic/object_swap.jsonl',
    'written': 'data_synthetic/object_written.jsonl',
}
CONDITIONS = {
    'original': ['original'],
    'real': ['real'],
    'real+swap': ['real', 'swap'],
    'real+written': ['real', 'written'],
    'real+swap+written': ['real', 'swap', 'written'],
}


def read(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f]


def load_splits():
    """Real val/test, plus every training source filtered so nothing overlaps val/test."""
    assign = statement_splits()
    real = read(SOURCES['real'])
    where = [assign[' '.join(r['tokens'])] for r in real]
    val = [r for r, w in zip(real, where) if w == 'val']
    test = [r for r, w in zip(real, where) if w == 'test']
    held_out = [set(w.lower() for w in r['tokens']) for r in val + test]

    def overlaps_held_out(r):
        words = set(w.lower() for w in r['tokens'])
        # a held-out statement inside an original line, or a near-copy of one
        return any(len(s & words) / len(s) >= 0.8 or _near(s, words, 0.8) for s in held_out)

    train = {
        'real': [r for r, w in zip(real, where) if w == 'train'],
        'original': [r for r in read(SOURCES['original']) if not overlaps_held_out(r)],
        'swap': [r for r in read(SOURCES['swap']) if assign.get(r['source']) == 'train'],
        'written': [r for r in read(SOURCES['written']) if not overlaps_held_out(r)],
    }
    dropped = {
        'original': len(read(SOURCES['original'])) - len(train['original']),
        'swap': len(read(SOURCES['swap'])) - len(train['swap']),
        'written': len(read(SOURCES['written'])) - len(train['written']),
    }
    return train, val, test, dropped


def encode(tok, rows, first_subword_only):
    from datasets import Dataset

    def fn(batch):
        enc = tok(batch['tokens'], truncation=True, is_split_into_words=True)
        enc['labels'] = []
        for i, tags in enumerate(batch['ner_tags']):
            out, prev = [], None
            for wid in enc.word_ids(i):
                if wid is None:
                    out.append(-100)
                elif wid != prev:
                    out.append(tags[wid])
                elif first_subword_only:
                    out.append(-100)
                else:  # continuation subword: B -> I, as tokenizer.py
                    out.append(I if tags[wid] == B else tags[wid])
                prev = wid
            enc['labels'].append(out)
        return enc

    ds = Dataset.from_list([{'tokens': r['tokens'], 'ner_tags': r['ner_tags']} for r in rows])
    return ds.map(fn, batched=True, remove_columns=ds.column_names)


def compute_metrics(eval_pred):
    from seqeval.metrics import f1_score, precision_score, recall_score
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    gold = [[NAMES[l] for l in lab if l != -100] for lab in labels]
    pred = [[NAMES[p] for p, l in zip(pr, lab) if l != -100] for pr, lab in zip(preds, labels)]
    return {'precision': precision_score(gold, pred, zero_division=0),
            'recall': recall_score(gold, pred, zero_division=0),
            'f1': f1_score(gold, pred, zero_division=0)}


def run(condition, seed, train_sets, val, test, args):
    import torch
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, TrainingArguments)

    rows = [r for src in CONDITIONS[condition] for r in train_sets[src]]
    tok = AutoTokenizer.from_pretrained(args.model, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=3, ignore_mismatched_sizes=True,
        id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)})
    out_dir = tempfile.mkdtemp(prefix=f'objaug_{condition}_')
    trainer = WeightedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=out_dir, eval_strategy='epoch', save_strategy='epoch',
            learning_rate=2e-5, num_train_epochs=args.epochs, weight_decay=0.01,
            per_device_train_batch_size=8, load_best_model_at_end=True,
            metric_for_best_model='f1', save_total_limit=1, report_to='none',
            logging_strategy='epoch', seed=seed),
        train_dataset=encode(tok, rows, False),
        eval_dataset=encode(tok, val, True),
        data_collator=DataCollatorForTokenClassification(tok),
        processing_class=tok,
        compute_metrics=compute_metrics,
        class_weights=class_weights([r['ner_tags'] for r in rows]),
    )
    trainer.train()
    best_val = trainer.state.best_metric
    test_m = trainer.predict(encode(tok, test, True), metric_key_prefix='test').metrics
    result = {
        'condition': condition, 'seed': seed,
        'n_train': {src: len(train_sets[src]) for src in CONDITIONS[condition]},
        'val_f1': best_val, 'test_precision': test_m['test_precision'],
        'test_recall': test_m['test_recall'], 'test_f1': test_m['test_f1'],
    }
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(out_dir, ignore_errors=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[42])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--model', default='PlanTL-GOB-ES/RoBERTalex')
    ap.add_argument('--out', default='results/object_aug.jsonl')
    args = ap.parse_args()

    train_sets, val, test, dropped = load_splits()
    print(f'val={len(val)} test={len(test)} real statements | training rows: '
          + ', '.join(f'{k}={len(v)}' for k, v in train_sets.items())
          + f' | dropped for overlapping val/test or not from train: {dropped}')

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    results = []
    for seed in args.seeds:
        for condition in args.conditions:
            print(f'\n=== {condition}  seed={seed} ===')
            r = run(condition, seed, train_sets, val, test, args)
            results.append(r)
            with open(args.out, 'a', encoding='utf-8') as f:
                f.write(json.dumps(r) + '\n')
            print(f"{condition}: TEST F1={r['test_f1']:.3f} (P={r['test_precision']:.3f} "
                  f"R={r['test_recall']:.3f})  best val F1={r['val_f1']:.3f}")

    print(f'\n{"condition":<20} {"test F1":>14} {"val F1":>8}   ({len(test)} test statements, results in {args.out})')
    for c in args.conditions:
        f1 = [r['test_f1'] for r in results if r['condition'] == c]
        vf = [r['val_f1'] for r in results if r['condition'] == c]
        spread = f' +- {np.std(f1):.3f}' if len(f1) > 1 else ''
        print(f'{c:<20} {np.mean(f1):>7.3f}{spread:<7} {np.mean(vf):>8.3f}')


if __name__ == '__main__':
    main()
