"""Joint IG tagger: one shared encoder, one 3-label head per component.

Trains a single RoBERTalex over every statement and predicts all components at
once, so the encoder can learn how they relate (an actor before the modal, the
object after the verb). Scored on the same statements and metric as the
separate models from train.py (shared split from splits.statement_splits,
strict seqeval at word level), then printed side by side with them.

    python joint/train_joint.py                                  # all four components
    python joint/train_joint.py --components deontic attribute object
    python joint/train_joint.py --model xlm-roberta-base --out joint/models_xlmr

A statement missing from a component's jsonl (build_datasets.py dropped it there)
still trains the other heads; that head's loss ignores it.
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from build_datasets import COMPONENTS  # noqa: E402  (label names per component)
from splits import statement_splits  # noqa: E402
from weighting import class_weights  # noqa: E402

B, I = 1, 2


# ---------- data ----------

def load_examples(components):
    """[{"tokens": [...], "tags": {component: [ids] or None}}], one per statement."""
    per_comp, order = {}, {}  # order: dict as an insertion-ordered set
    for c in components:
        per_comp[c] = {}
        with open(os.path.join(ROOT, "labeled_data", f"{c}.jsonl"), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key = " ".join(row["tokens"])
                per_comp[c].setdefault(key, row)
                order.setdefault(key, None)
    examples = []
    for key in order:
        tokens = next(per_comp[c][key]["tokens"] for c in components if key in per_comp[c])
        tags = {c: per_comp[c][key]["ner_tags"] if key in per_comp[c] else None
                for c in components}
        examples.append({"key": key, "tokens": tokens, "tags": tags})
    return examples


def encode(tokenizer, batch, components, first_subword_only, device):
    enc = tokenizer([e["tokens"] for e in batch], is_split_into_words=True,
                    truncation=True, padding=True, return_tensors="pt")
    labels = {}
    for c in components:
        rows = []
        for i, e in enumerate(batch):
            tags, out, prev = e["tags"][c], [], None
            for wid in enc.word_ids(i):
                if wid is None or tags is None:
                    out.append(-100)
                elif wid != prev:
                    out.append(tags[wid])
                elif first_subword_only:
                    out.append(-100)
                else:  # continuation subword: B -> I, same as tokenizer.py
                    out.append(I if tags[wid] == B else tags[wid])
                prev = wid
            rows.append(out)
        labels[c] = torch.tensor(rows, device=device)
    return {k: v.to(device) for k, v in enc.items()}, labels, enc


# ---------- model ----------

class JointTagger(nn.Module):
    def __init__(self, model_name, components):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(getattr(self.encoder.config, "hidden_dropout_prob", 0.1))
        self.heads = nn.ModuleDict({c: nn.Linear(hidden, 3) for c in components})

    def forward(self, input_ids, attention_mask, **_):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = self.dropout(x)
        return {c: head(x) for c, head in self.heads.items()}


# ---------- eval ----------

@torch.no_grad()
def predict(model, tokenizer, examples, components, device, batch_size=16):
    """Word-level predictions (first subword), {component: [[ids per word]]}."""
    model.eval()
    preds = {c: [] for c in components}
    for k in range(0, len(examples), batch_size):
        batch = examples[k:k + batch_size]
        inputs, _, enc = encode(tokenizer, batch, components, True, device)
        logits = model(**inputs)
        for c in components:
            ids = logits[c].argmax(-1).tolist()
            for j, e in enumerate(batch):
                word, seen = [0] * len(e["tokens"]), set()
                for pos, wid in enumerate(enc.word_ids(j)):
                    if wid is not None and wid not in seen:
                        seen.add(wid)
                        word[wid] = ids[j][pos]
                preds[c].append(word)
    return preds


def score(examples, preds, components):
    """Strict seqeval P/R/F1 per component, over the statements that component has."""
    from seqeval.metrics import f1_score, precision_score, recall_score
    out = {}
    for c in components:
        names = COMPONENTS[c][1]
        gold, pred = [], []
        for e, p in zip(examples, preds[c]):
            if e["tags"][c] is not None:
                gold.append([names[t] for t in e["tags"][c]])
                pred.append([names[t] for t in p])
        out[c] = {
            "precision": precision_score(gold, pred, zero_division=0),
            "recall": recall_score(gold, pred, zero_division=0),
            "f1": f1_score(gold, pred, zero_division=0),
            "n_statements": len(gold),
        }
    return out


# ---------- train ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", nargs="+", default=list(COMPONENTS), choices=list(COMPONENTS))
    ap.add_argument("--model", default="PlanTL-GOB-ES/RoBERTalex")
    ap.add_argument("--epochs", type=int, default=20)      # same as train.py
    ap.add_argument("--lr", type=float, default=2e-5)      # same as train.py
    ap.add_argument("--batch-size", type=int, default=8)   # Trainer default, as in train.py
    ap.add_argument("--unweighted", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overfit", type=int, metavar="N",
                    help="sanity check: train, validate and test on the same N statements; F1 should approach 1")
    ap.add_argument("--out", default=os.path.join(ROOT, "joint", "models"))
    args = ap.parse_args()

    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  components={args.components}  model={args.model}")

    comps = args.components
    examples = load_examples(comps)
    assign = statement_splits()
    split = {s: [e for e in examples if assign[e["key"]] == s] for s in ("train", "val", "test")}
    if args.overfit:
        split = {s: split["train"][:args.overfit] for s in split}
    print({s: len(v) for s, v in split.items()}, "statements")

    weights = {}
    for c in comps:
        tags = [e["tags"][c] for e in split["train"] if e["tags"][c] is not None]
        weights[c] = (torch.ones(3) if args.unweighted else class_weights(tags)).to(device)
        print(f"  {c:<10} train statements={len(tags):<4} weights={[round(w, 2) for w in weights[c].tolist()]}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, add_prefix_space=True)
    model = JointTagger(args.model, comps).to(device)

    # AdamW + linear decay, no warmup, weight decay off for bias/LayerNorm, grad
    # clip 1.0: the Trainer defaults train.py runs with.
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    steps_per_epoch = math.ceil(len(split["train"]) / args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps_per_epoch * args.epochs)

    history, best, best_state = [], -1.0, None
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = split["train"][:]
        rng.shuffle(order)
        total = 0.0
        for k in range(0, len(order), args.batch_size):
            inputs, labels, _ = encode(tokenizer, order[k:k + args.batch_size], comps, False, device)
            logits = model(**inputs)
            loss = 0.0
            for c in comps:
                if (labels[c] != -100).any():  # every statement in the batch may lack c
                    loss = loss + F.cross_entropy(logits[c].view(-1, 3), labels[c].view(-1),
                                                  weight=weights[c], ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()

        val = score(split["val"], predict(model, tokenizer, split["val"], comps, device), comps)
        mean_f1 = float(np.mean([val[c]["f1"] for c in comps]))
        history.append({"epoch": epoch, "loss": total / steps_per_epoch, "val_mean_f1": mean_f1,
                        **{f"val_{c}_f1": val[c]["f1"] for c in comps}})
        print(f"epoch {epoch:>2}  loss={total / steps_per_epoch:.4f}  val mean F1={mean_f1:.3f}  "
              + "  ".join(f"{c}={val[c]['f1']:.3f}" for c in comps))
        if mean_f1 > best:  # strictly better, so ties keep the earlier epoch (as Trainer does)
            best = mean_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    model.load_state_dict(best_state)
    test = score(split["test"], predict(model, tokenizer, split["test"], comps, device), comps)

    os.makedirs(args.out, exist_ok=True)
    final = os.path.join(args.out, "final")
    model.encoder.save_pretrained(final)
    tokenizer.save_pretrained(final)
    torch.save(model.heads.state_dict(), os.path.join(final, "heads.pt"))
    with open(os.path.join(final, "joint_config.json"), "w") as f:
        json.dump({"components": comps, "labels": {c: COMPONENTS[c][1] for c in comps},
                   "base_model": args.model, "best_epoch": best_epoch}, f, indent=1)
    with open(os.path.join(args.out, "test_metrics.json"), "w") as f:
        json.dump(test, f, indent=1)
    with open(os.path.join(args.out, "log_history.json"), "w") as f:
        json.dump(history, f, indent=1)

    print(f"\nbest epoch {best_epoch} (val mean F1 {best:.3f}); TEST, strict word-level F1:")
    print(f"{'component':<10} {'joint':>7} {'separate':>9}   (separate = models/<name>/test_metrics.json from train.py)")
    for c in comps:
        sep_path = os.path.join(ROOT, "models", c, "test_metrics.json")
        sep = f"{json.load(open(sep_path))['test_f1']:.3f}" if os.path.exists(sep_path) else "-"
        print(f"{c:<10} {test[c]['f1']:>7.3f} {sep:>9}   P={test[c]['precision']:.3f} "
              f"R={test[c]['recall']:.3f} n={test[c]['n_statements']}")


if __name__ == "__main__":
    main()
