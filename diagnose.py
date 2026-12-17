"""Is the 0.6 F1 a data problem or a model/training problem?

Runs k-fold cross-validation x training-set fractions (learning curve) per
component and scores every run at the WORD level (first subword, same rule as
inference). Also scores a no-training lexicon baseline on the same folds.

    python diagnose.py                                   # full grid
    python diagnose.py --components object --folds 2 --fractions 1.0 --epochs 2   # smoke test
    python diagnose.py --model xlm-roberta-base --out diagnostics_xlmr            # model comparison

Writes <out>/results.csv (one row per run x split) and prints a summary.
How to read it: see the "Reading the results" section printed at the end.
"""
import argparse
import csv
import gc
import json
import os
import tempfile
from statistics import mean, pstdev

import numpy as np

COMPONENTS = ["deontic", "attribute", "object"]
LABEL_NAMES = {
    "deontic": ["O", "B-DEO", "I-DEO"],
    "object": ["O", "B-DOBJ", "I-DOBJ"],
    "attribute": ["O", "B-ATTR", "I-ATTR"],
}
B, I = 1, 2


# ---------- data ----------

def load_rows(name):
    with open(f"labeled_data/{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def kfold(n, k, seed):
    perm = np.random.RandomState(seed).permutation(n)
    folds = np.array_split(perm, k)
    for i in range(k):
        test = folds[i].tolist()
        train = np.concatenate([folds[j] for j in range(k) if j != i]).tolist()
        yield train, test


def subsample(train_idx, fraction, seed):
    """Nested subsets: 25% is a prefix of 50%, so curve points are comparable."""
    perm = np.random.RandomState(seed).permutation(len(train_idx))
    n = max(1, round(len(train_idx) * fraction))
    return [train_idx[i] for i in perm[:n]]


# ---------- scoring (pure python, word level) ----------

def spans(tags):
    """BIO ids -> set of (start, end) word spans. A stray I starts a span (seqeval default)."""
    out, start = set(), None
    for i, t in enumerate(list(tags) + [0]):
        if t == B or (t == I and start is None):
            if start is not None:
                out.add((start, i))
            start = i
        elif t != I:
            if start is not None:
                out.add((start, i))
            start = None
    return out


def prf(tp_p, n_pred, tp_g, n_gold):
    p = tp_p / n_pred if n_pred else 0.0
    r = tp_g / n_gold if n_gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def score(gold_seqs, pred_seqs):
    exact = partial = missed = spurious = 0
    n_gold = n_pred = ov_pred_hit = ov_gold_hit = 0
    tok_tp = tok_pred = tok_gold = 0
    for g, p in zip(gold_seqs, pred_seqs):
        gs, ps = spans(g), spans(p)
        n_gold += len(gs)
        n_pred += len(ps)
        overlaps = lambda a, b: a[0] < b[1] and b[0] < a[1]
        for s in gs:
            if s in ps:
                exact += 1
            elif any(overlaps(s, q) for q in ps):
                partial += 1
            else:
                missed += 1
            ov_gold_hit += any(overlaps(s, q) for q in ps)
        for q in ps:
            hit = any(overlaps(q, s) for s in gs)
            ov_pred_hit += hit
            spurious += not hit
        for a, b in zip(g, p):
            tok_gold += a != 0
            tok_pred += b != 0
            tok_tp += a != 0 and b != 0
    return {
        "strict_f1": prf(exact, n_pred, exact, n_gold),   # exact span match (what train.py reports)
        "overlap_f1": prf(ov_pred_hit, n_pred, ov_gold_hit, n_gold),  # any overlap counts
        "token_f1": prf(tok_tp, tok_pred, tok_tp, tok_gold),  # word inside-entity or not
        "n_gold": n_gold, "n_pred": n_pred,
        "exact": exact, "partial": partial, "missed": missed, "spurious": spurious,
    }


# ---------- lexicon baseline (no training) ----------

def lexicon_predict(train_rows, test_rows):
    lex = set()
    for r in train_rows:
        for s, e in spans(r["ner_tags"]):
            lex.add(tuple(w.lower() for w in r["tokens"][s:e]))
    max_len = max((len(x) for x in lex), default=0)
    preds = []
    for r in test_rows:
        words = [w.lower() for w in r["tokens"]]
        tags, i = [0] * len(words), 0
        while i < len(words):
            for n in range(min(max_len, len(words) - i), 0, -1):  # longest match first
                if tuple(words[i:i + n]) in lex:
                    tags[i] = B
                    tags[i + 1:i + n] = [I] * (n - 1)
                    i += n
                    break
            else:
                i += 1
        preds.append(tags)
    return preds


# ---------- model ----------

def train_and_predict(model_name, name, train_rows, eval_sets, epochs, seed, weighted):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer,
                              TrainingArguments)

    tok = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)

    def encode(batch):
        enc = tok(batch["tokens"], truncation=True, is_split_into_words=True)
        enc["labels"] = []
        for i, labels in enumerate(batch["ner_tags"]):
            out, prev = [], None
            for wid in enc.word_ids(i):
                if wid is None:
                    out.append(-100)
                elif wid != prev:
                    out.append(labels[wid])
                else:  # continuation subword: B -> I, same as tokenizer.py
                    out.append(labels[wid] + 1 if labels[wid] == B else labels[wid])
                prev = wid
            enc["labels"].append(out)
        return enc

    ds = Dataset.from_list(train_rows)
    ds = ds.map(encode, batched=True, remove_columns=ds.column_names)

    labels = LABEL_NAMES[name]
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=3,
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
    )
    args = TrainingArguments(
        output_dir=os.path.join(tempfile.gettempdir(), f"diag_{name}"),
        learning_rate=2e-5, num_train_epochs=epochs, weight_decay=0.01,
        per_device_train_batch_size=8,
        eval_strategy="no", save_strategy="no", logging_strategy="no",
        report_to="none", seed=seed,
    )
    common = dict(model=model, args=args, train_dataset=ds,
                  data_collator=DataCollatorForTokenClassification(tok),
                  processing_class=tok)
    if weighted:
        from train import CLASS_WEIGHTS, WeightedTrainer
        trainer = WeightedTrainer(
            class_weights=torch.tensor(CLASS_WEIGHTS[name], dtype=torch.float), **common)
    else:
        trainer = Trainer(**common)
    trainer.train()

    model.eval()
    results = {}
    for split, rows in eval_sets.items():
        preds = []
        for k in range(0, len(rows), 16):
            chunk = rows[k:k + 16]
            enc = tok([r["tokens"] for r in chunk], is_split_into_words=True,
                      truncation=True, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                ids = model(**enc).logits.argmax(-1).tolist()
            for j, r in enumerate(chunk):
                word = [0] * len(r["tokens"])
                seen = set()
                for pos, wid in enumerate(enc.word_ids(j)):
                    if wid is not None and wid not in seen:
                        seen.add(wid)
                        word[wid] = ids[j][pos]
                preds.append(word)
        results[split] = preds

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ---------- main ----------

def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["component"], r["method"], r["fraction"], r["split"])
        groups.setdefault(key, []).append(r)
    print(f"\n{'component':<10} {'method':<8} {'frac':>5} {'split':<5} "
          f"{'strict':>12} {'overlap':>12} {'token':>12}   exact/partial/missed/spurious (sum over folds)")
    for key in sorted(groups):
        g = groups[key]
        ms = lambda m: f"{mean(x[m] for x in g):.2f}+-{pstdev(x[m] for x in g):.2f}"
        errs = "/".join(str(sum(x[e] for x in g)) for e in ("exact", "partial", "missed", "spurious"))
        print(f"{key[0]:<10} {key[1]:<8} {key[2]:>5} {key[3]:<5} "
              f"{ms('strict_f1'):>12} {ms('overlap_f1'):>12} {ms('token_f1'):>12}   {errs}")
    print("""
Reading the results (use the test rows, compare means against the +- spread):
  * model test strict F1 still rising from frac 0.75 -> 1.0      -> more data helps (data-limited)
  * curve flat, overlap F1 >> strict F1, many 'partial'           -> boundary inconsistency in labels
  * train F1 high, test F1 low                                    -> doesn't generalise: too little / too varied data
  * train F1 low too                                              -> labels contradict, or training problem
  * lexicon ~= model                                              -> model is mostly memorising phrases
  * another --model clearly beats this one on the same folds     -> model / training problem
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", nargs="+", default=COMPONENTS, choices=COMPONENTS)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--model", default="PlanTL-GOB-ES/RoBERTalex")
    ap.add_argument("--unweighted", action="store_true", help="plain cross-entropy instead of CLASS_WEIGHTS")
    ap.add_argument("--no-model", action="store_true", help="lexicon baseline only (fast, no GPU)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="diagnostics")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    path = f"{args.out}/results.csv"
    results = []
    fields = ["component", "method", "fold", "fraction", "split", "n_train",
              "strict_f1", "overlap_f1", "token_f1", "n_gold", "n_pred",
              "exact", "partial", "missed", "spurious"]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        def emit(row):
            results.append(row)
            writer.writerow(row)
            f.flush()
            print(f"  {row['component']:<10} {row['method']:<8} fold={row['fold']} frac={row['fraction']} "
                  f"{row['split']:<5} strict={row['strict_f1']:.3f} overlap={row['overlap_f1']:.3f}")

        for name in args.components:
            data = load_rows(name)
            print(f"\n=== {name}: {len(data)} examples, {args.folds} folds ===")
            for fold, (train_idx, test_idx) in enumerate(kfold(len(data), args.folds, args.seed)):
                test_rows = [data[i] for i in test_idx]
                for frac in args.fractions:
                    sub = subsample(train_idx, frac, args.seed + fold)
                    train_rows = [data[i] for i in sub]
                    base = dict(component=name, fold=fold, fraction=frac, n_train=len(train_rows))

                    lex = lexicon_predict(train_rows, test_rows)
                    emit({**base, "method": "lexicon", "split": "test",
                          **score([r["ner_tags"] for r in test_rows], lex)})

                    if args.no_model:
                        continue
                    preds = train_and_predict(
                        args.model, name, train_rows,
                        {"train": train_rows, "test": test_rows},
                        args.epochs, args.seed, not args.unweighted)
                    for split, rows in (("train", train_rows), ("test", test_rows)):
                        emit({**base, "method": "model", "split": split,
                              **score([r["ner_tags"] for r in rows], preds[split])})

    print(f"\nwrote {path}")
    summarize(results)


if __name__ == "__main__":
    main()
