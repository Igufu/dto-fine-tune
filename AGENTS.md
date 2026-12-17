# dto-fine-tune

Fine-tunes token-classification models that tag **Institutional Grammar (IG)** components in Spanish regulatory text, NER-style with BIO labels. The corpus is a Chilean decree (DS 31/2016, the Santiago atmospheric decontamination plan). Comments in the code are often in Spanish.

## IG components

One independent 3-label model per component (`O`, `B-X`, `I-X`; ids 0/1/2):

| dataset     | brat class     | labels             | IG meaning                                   |
|-------------|----------------|--------------------|----------------------------------------------|
| `deontic`   | `Deontic`      | `B-DEO`/`I-DEO`    | modal force: *deberá*, *podrá*, *no podrá*   |
| `attribute` | `Attribute`    | `B-ATTR`/`I-ATTR`  | actor the statement binds (e.g. a Ministerio) |
| `object`    | `DirectObject` | `B-DOBJ`/`I-DOBJ`  | what the action acts on                      |

The label lists live in `metrics.py` (`LABEL_NAMES`) and are duplicated in `build_datasets.py`; keep both in step. `tokenizer.shift_label` assumes odd id = `B-`, so the id order is load-bearing.

## Model

`PlanTL-GOB-ES/RoBERTalex`: a RoBERTa (not BERT) pretrained on Spanish legal text. Its byte-level BPE tokenizer needs `add_prefix_space=True` whenever input is pre-split (`is_split_into_words=True`), in training and inference alike.

## Pipeline

1. `build_datasets.py`: `input/document.txt` + `input/standoff_comp.ann` (brat standoff) → `labeled_data/{deontic,object,attribute}.jsonl`, rows of `{"tokens", "ner_tags"}`. Splits on spaces, peels punctuation into its own `O` token, one example per line of text.
2. `tokenizer.py`: loads the jsonl, tokenizes, aligns labels to subwords (continuation subwords get the `I-` label, not `-100`).
3. `metrics.py`: seqeval precision/recall/F1 per component.
4. `train.py`: per component, 80/20 near-duplicate-grouped split (seed 42, `splits.py`), `WeightedTrainer` with hand-tuned `CLASS_WEIGHTS`, 20 epochs, best checkpoint by F1 → `models/<name>/final`, plus `log_history.json` and `val_counts.json` for the plots.
5. `inference.py`: runs the three models over `input/chap_1_&_2.txt` → `predictions.ann` (brat format, same class names).

## Running

Training runs on Colab, not locally: `train.ipynb` clones `github.com/Igufu/dto-fine-tune` and runs the scripts, then plots metrics and renders predicted spans. A code change reaches the notebook only after it is pushed. `models/` and `predictions.ann` exist only on the Colab runtime. `overfit.ipynb` is the pipeline health check: 10 deontic examples, train = eval, F1 should approach 1.0.

`diagnose.ipynb` runs `diagnose.py`, which answers "is the data or the model the limit?": k-fold cross-validation × training-set fractions (learning curve), word-level strict/overlap/token F1, error counts by type (exact/partial/missed/spurious), and a no-training lexicon baseline. `--no-model` runs only the baseline, locally and in seconds.

`requirements.txt` omits `torch`, `accelerate` and `matplotlib` because Colab supplies them (the notebooks pip-install `accelerate` explicitly).

## Gotchas

- `tokenizer.py` and `metrics.py` do work at import time: `tokenizer.py` loads and maps every dataset and an unused model; `metrics.py` runs an assert. Importing either is slow and noisy.
- Only lines containing at least one span become examples, so the models never train on all-`O` lines, while inference runs over every line. Expect false positives on boilerplate.
- Eval F1 in `train.py` is scored over every subword. `overfit.ipynb` scores the first subword per word, matching `aggregation_strategy="first"` in inference. The two numbers are not comparable.
- `chap_1_&_2.txt` is exactly `document.txt[:59273]`, and every annotation starts after offset 59363, so the inference text is the unannotated prefix: no gold labels exist for it. The prediction viewer reads optional gold from `input/gold.ann`.
- `standoff_comp.ann` contains duplicate and overlapping spans; `tag_id` keeps the first span that matches.
- A Deontic span in `standoff_comp.ann` is modal + main verb (*deberán presentar*, *gestionará*, *se exceptúan*), so it merges IG Deontic and Aim rather than marking the modal alone.
- Annotation is partial: of 547 non-empty lines in the annotated region, 204 carry any span; 63 lines with a modal verb have no Deontic span, and 18 modal words sit as `O` inside Deontic training lines. Some "spurious" predictions are correct, so F1 is a lower bound.
- The decree repeats near-identical clauses (about 8% of rows are near-duplicates). A random split puts copies on both sides and inflates test scores, so split with `splits.py` (`group_train_test_split`, `group_kfold`), never `Dataset.train_test_split`.
- `build_datasets.py` trims whitespace from span edges; `inference.py` also trims punctuation and drops spans made only of stopwords.
