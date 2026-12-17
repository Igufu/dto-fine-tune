"""Runs the trained per-component models over the coded part of the decree
(Chapter III to the end of input/document.txt) and checks them against the
manual IG coding.

Writes, with character offsets into input/document.txt:
  predictions.ann        the models' spans
  gold.ann               the coders' spans (built by build_datasets.py from the CSV)
                         for every coded statement found verbatim in the document
  test_statements.json   [start, end] of each test statement (splits.statement_splits)

and prints strict span P/R/F1 per component on the test statements only. The
rest of Chapter III onward trained the models, so scores there would be inflated;
train.py's test F1 is the reference number, this is the end-to-end check on
whole lines of the real document.
"""
import json
import re
import string

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from build_datasets import build, tokenize
from splits import statement_splits

MODELS = {
    "deontic": ("models/deontic/final", "Deontic"),
    "object": ("models/object/final", "DirectObject"),
    "attribute": ("models/attribute/final", "Attribute"),
    "aim": ("models/aim/final", "Aim"),
}

DOCUMENT_PATH = "input/document.txt"
START_MARKER = "CAPÍTULO III"  # the CSV codes Chapter III to the end
OUTPUT_PATH = "predictions.ann"
GOLD_PATH = "gold.ann"
TEST_PATH = "test_statements.json"

PUNCT = set(string.punctuation + "¿¡«»")
STOPWORDS = {"de", "la", "el", "los", "las", "y", "a", "en", "del", "que", "por", "con"}


def clean_span(start, end, doc):
    while start < end and (doc[start] in PUNCT or doc[start].isspace()):
        start += 1
    while end > start and (doc[end - 1] in PUNCT or doc[end - 1].isspace()):
        end -= 1
    return start, end


def locate(text, doc):
    """Map each char of a whitespace-normalized statement to its offset in the
    document, or None if the statement is not in it verbatim."""
    m = re.search(r"\s+".join(re.escape(w) for w in text.split(" ")), doc)
    if not m:
        return None
    mapping, j = [], m.start()
    for ch in text:
        mapping.append(j)
        if ch == " ":
            while doc[j].isspace():
                j += 1
        else:
            j += 1
    return mapping


def gold_and_test(doc):
    """Gold spans and, per component, the test statements it can be scored on."""
    _, _, _, _, records = build()
    assign = statement_splits()
    gold, test_ranges = set(), {name: [] for name in MODELS}
    located = n_test = test_located = 0
    for r in records:
        key = " ".join(r["text"][s:e] for s, e in tokenize(r["text"]))
        is_test = assign.get(key) == "test"
        n_test += is_test
        mapping = locate(r["text"], doc)
        if mapping is None:
            continue
        located += 1
        test_located += is_test
        span = (mapping[0], mapping[-1] + 1)
        for name, (_, cls) in MODELS.items():
            spans = r["spans"][name]
            if spans is None:  # build_datasets could not label this one reliably
                continue
            for s, e in spans:
                gold.add((cls, mapping[s], mapping[e - 1] + 1))
            if is_test:
                test_ranges[name].append(span)
    print(f"coded statements found in the document: {located}/{len(records)} "
          f"(test: {test_located}/{n_test})")
    return gold, test_ranges


def predict(doc, start):
    device = 0 if torch.cuda.is_available() else -1
    spans = []
    for name, (path, cls) in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(path, add_prefix_space=True)
        model = AutoModelForTokenClassification.from_pretrained(path)
        nlp = pipeline("ner", model=model, tokenizer=tokenizer,
                       aggregation_strategy="first", device=device)
        offset = 0
        for line in doc.split("\n"):
            if offset + len(line) > start and line.strip():
                for e in nlp(line):
                    s, t = clean_span(offset + int(e["start"]), offset + int(e["end"]), doc)
                    if s >= t or s < start or "\t" in doc[s:t]:  # a tab would break the .ann line
                        continue
                    words = doc[s:t].split()
                    if not words or all(w.lower() in STOPWORDS for w in words):
                        continue
                    spans.append((cls, s, t))
            offset += len(line) + 1
    return spans


def write_ann(path, spans, doc):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, (cls, s, e) in enumerate(sorted(spans, key=lambda x: (x[1], x[2], x[0])), 1):
            f.write(f"T{i}\t{cls} {s} {e}\t{doc[s:e]}\n")


def main():
    with open(DOCUMENT_PATH, encoding="utf-8") as f:
        doc = f.read()
    start = doc.find(START_MARKER)
    assert start >= 0, f"{START_MARKER!r} not found in {DOCUMENT_PATH}"

    gold, test_ranges = gold_and_test(doc)
    pred = predict(doc, start)
    write_ann(OUTPUT_PATH, pred, doc)
    write_ann(GOLD_PATH, gold, doc)
    all_test = sorted({r for ranges in test_ranges.values() for r in ranges})
    with open(TEST_PATH, "w") as f:
        json.dump(all_test, f)
    print(f"wrote {len(pred)} predicted spans -> {OUTPUT_PATH}, {len(gold)} gold spans -> "
          f"{GOLD_PATH}, {len(all_test)} test statements -> {TEST_PATH}")

    print("\nTEST statements only, strict span match on whole document lines:")
    print(f"{'component':<10} {'P':>6} {'R':>6} {'F1':>6}   gold  pred  statements")
    for name, (_, cls) in MODELS.items():
        ranges = test_ranges[name]
        inside = lambda s: any(a <= s < b for a, b in ranges)  # noqa: E731
        g = {x for x in gold if x[0] == cls and inside(x[1])}
        p = {x for x in pred if x[0] == cls and inside(x[1])}
        tp = len(g & p)
        prec = tp / len(p) if p else 0.0
        rec = tp / len(g) if g else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"{name:<10} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f}   {len(g):>4}  {len(p):>4}  {len(ranges)}")


if __name__ == "__main__":
    main()
