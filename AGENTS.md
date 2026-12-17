# dto-fine-tune

Fine-tunes token-classification models that tag **Institutional Grammar (IG 2.0)** components in Spanish regulatory text, NER-style with BIO labels. The corpus is a Chilean decree (DS 31/2016, the Santiago atmospheric decontamination plan). Comments in the code are often in Spanish.

## IG components

One independent 3-label model per component (`O`, `B-X`, `I-X`; ids 0/1/2):

| dataset     | CSV column / `.ann` class            | labels            | IG meaning                                        |
|-------------|--------------------------------------|-------------------|---------------------------------------------------|
| `deontic`   | `Deontic` / `Deontic`                | `B-DEO`/`I-DEO`   | the modal alone: *deberán*, *podrá*, *no podrá*   |
| `aim`       | `Aim` / `Aim`                        | `B-AIM`/`I-AIM`   | the action verb: *presentar*, *desarrollará*      |
| `attribute` | `Attribute` / `Attribute`            | `B-ATTR`/`I-ATTR` | the actor, without its descriptors                |
| `object`    | `Direct Object (Content)` / `DirectObject` | `B-DOBJ`/`I-DOBJ` | what the action acts on, without its descriptors |

The label lists live in `metrics.py` (`LABEL_NAMES`) and are duplicated in `build_datasets.py` (`COMPONENTS`) and `diagnose.py`; a new component is also added to `tokenizer.raw_datasets`, `inference.MODELS` and `train.ipynb` (`CLASSES`, `COLORS`). `tokenizer.shift_label` assumes odd id = `B-`, so the id order is load-bearing.

## Labels come from the manual IG coding

`sources/PLAN_INSUMO_automatizado_v1-1.csv` is the hand coding of every institutional statement from Chapter III to the end (one row per statement; `Raw Statement` holds its literal text). `sources/Notas guia_IG2_DS31*.pdf` is the coding guide for it: read it before changing how components are labeled. `sources/Institutional Grammar 2.0 Codebook-1.pdf` is the general IG 2.0 codebook.

- The CSV is **cp850**, not UTF-8 or Latin-1 (`\xa2` = ó, `\xa0` = á, `\xa4` = ñ).
- Bracketed text is the coder's inference, not literal text: `[Titulares de] buses` → only *buses* is a span; `[deberá]` marks a future-tense verb with no modal, which gets no Deontic span (the verb is the Aim). Unbracketed values that still are not in the text (an actor carried over from the previous statement) are treated the same way.
- `input/standoff_comp.ann` is an older, partial export. Its Deontic spans merge modal + verb and many components are unlabeled. No script reads it.

## Model

`PlanTL-GOB-ES/RoBERTalex`: a RoBERTa (not BERT) pretrained on Spanish legal text. Its byte-level BPE tokenizer needs `add_prefix_space=True` whenever input is pre-split (`is_split_into_words=True`), in training and inference alike.

## Pipeline

1. `build_datasets.py`: CSV → `labeled_data/{deontic,aim,attribute,object}.jsonl`, rows of `{"tokens", "ner_tags", "statements"}`. One example per unique Raw Statement, labeled with the components of every row that codes it or a statement embedded in it, so statements are fully labeled and statements without a component (constitutive ones, implicit modals) are all-`O` examples. Splits on spaces, peels punctuation into its own token, trims leading articles from spans. It prints, per component, how many values were implicit and how many statements it dropped because the text may mention a value in a form it cannot match.
2. `tokenizer.py`: loads the jsonl, tokenizes, aligns labels to subwords. For training, continuation subwords get the `I-` label; with `first_subword_only=True` (eval sets) they get `-100`, so scores are one label per word.
3. `metrics.py`: seqeval precision/recall/F1 per component.
4. `train.py`: per component, the shared statement-level train/val/test split (`splits.statement_splits`: test 20%, val 15% of the rest, near-duplicates on one side), `WeightedTrainer` with weights from `weighting.class_weights`, 20 epochs. Val picks the best epoch; test is scored once at the end (word level, strict seqeval) → `test_metrics.json`. Also writes `models/<name>/final`, `log_history.json` and `val_counts.json` (test-set label counts) for the plots.
5. `inference.py`: runs the four models over Chapter III to the end of `input/document.txt` (the coded part) → `predictions.ann`, plus `gold.ann` (the coders' spans, from `build_datasets.build()`'s records) and `test_statements.json`, all with offsets into `document.txt`. It prints strict span F1 on the test statements only (64 of 71 are found verbatim in the document); `train.py`'s test F1 stays the reference number.

**Data experiments (object only).** `data_original/` holds the labeled data from before the switch to the CSV (commit 0ec1bbd, built from `standoff_comp.ann` by `data_original/build_from_ann.py`). `data_synthetic/make_synthetic.py` writes `object_swap.jsonl` (real training statements with their object swapped for another training object that followed the same determiner) and `object_written.jsonl` (from `object_written.txt`, statements written in the decree's style with `{{object}}` marks); rerun it after `build_datasets.py`, since the swap rows depend on the current split. `train_object_aug.py` trains the object model on original / real / real+swap / real+written / real+swap+written and scores all on the same real val/test statements; it drops original lines that contain a val/test statement (31 of 100) and synthetic rows not from training statements. `object_aug.ipynb` runs it on Colab.

`joint/` is the alternative to steps 4–5's one-model-per-component: `joint/train_joint.py` trains one encoder with a 3-label head per component (masking a head's loss on statements its jsonl lacks), on the same split and metric as `train.py`, and prints its test F1 next to `models/<name>/test_metrics.json`. It uses its own training loop (no `Trainer`) with `train.py`'s defaults: lr 2e-5, 20 epochs, batch 8, best epoch by val (mean F1 over components). `--overfit N` is its sanity check. `joint/joint.ipynb` runs both and plots the comparison. No inference script yet; `final/` holds the encoder, `heads.pt` and `joint_config.json`.

## Running

Training runs on Colab, not locally: `train.ipynb` pulls or clones `github.com/Igufu/dto-fine-tune` and runs the scripts, then plots metrics and renders predicted spans. A code change reaches the notebook only after it is pushed. `models/` and `predictions.ann` exist only on the Colab runtime. `overfit.ipynb` is the pipeline health check: 10 deontic examples, train = eval, F1 should approach 1.0.

`diagnose.ipynb` runs `diagnose.py`, which answers "is the data or the model the limit?": k-fold cross-validation × training-set fractions (learning curve), word-level strict/overlap/token F1, error counts by type (exact/partial/missed/spurious), and a no-training lexicon baseline. `--no-model` runs only the baseline, locally and in seconds; judge a model against it (Deontic's lexicon baseline alone is ~0.90 strict F1).

`requirements.txt` omits `torch`, `accelerate` and `matplotlib` because Colab supplies them (the notebooks pip-install `accelerate` explicitly).

## Gotchas

- `tokenizer.py` and `metrics.py` do work at import time: `tokenizer.py` loads and maps every dataset and an unused model; `metrics.py` runs an assert. Importing either is slow and noisy.
- Report F1 at word level (first subword), matching `aggregation_strategy="first"` in inference: `train.py`, `diagnose.py` and `overfit.ipynb` all do.
- Class weights are sqrt(count(O)/count(label)) from the training tags, I capped at B; they are computed per run, not hard-coded. An earlier hand-set object weight 3x above this rule made the model tag objects everywhere.
- The decree repeats near-identical clauses, and some statements are embedded in longer ones (both get labeled). A random split puts copies on both sides and inflates test scores, so split with `splits.py` (`statement_splits` for train/val/test, `group_kfold` for CV), never `Dataset.train_test_split`. Keep separate and joint models on `statement_splits`, or their test scores stop being comparable.
- Training examples are statements (median 37 words); inference runs on whole lines. Outside the test statements, Chapter III onward is training text, so predictions there look better than they are; `train.ipynb`'s viewer opens on a test statement. `input/chap_1_&_2.txt` (the preamble and Chapters I–II, which the guide leaves uncoded) has no gold labels and is no longer used.
- `inference.py` trims punctuation and drops spans made only of stopwords.
