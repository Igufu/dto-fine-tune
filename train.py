import json
import os

import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
)

from tokenizer import tokenizer, tokenized_datasets, raw_datasets, tokenize_and_align_labels
from metrics import LABEL_NAMES, compute_metrics_fns
from weighting import WeightedTrainer, class_weights as compute_class_weights
from splits import group_train_test_split

MODEL_CHECKPOINT = "PlanTL-GOB-ES/RoBERTalex"

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)


def main():
    for name, dataset in tokenized_datasets.items():
        # train / val / test, near-duplicate lines kept on one side of every cut.
        # val picks the best epoch; test is touched once, at the end, so its F1
        # is not inflated by the checkpoint choice.
        raw = raw_datasets[name]
        rest_idx, test_idx = group_train_test_split(raw["tokens"], test_size=0.2, seed=42)
        tr, va = group_train_test_split(
            [raw[i]["tokens"] for i in rest_idx], test_size=0.15, seed=42
        )
        train_idx = [rest_idx[i] for i in tr]
        val_idx = [rest_idx[i] for i in va]

        def word_level(idx):
            # one label per word (first subword), same as diagnose.py and inference
            sub = raw.select(idx)
            return sub.map(
                tokenize_and_align_labels, batched=True,
                fn_kwargs={"first_subword_only": True}, remove_columns=sub.column_names,
            )

        split = {
            "train": dataset.select(train_idx),
            "val": word_level(val_idx),
            "test": word_level(test_idx),
        }
        print(f"{name}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} lines")

        label_names = LABEL_NAMES[name]
        id2label = {i: l for i, l in enumerate(label_names)}
        label2id = {l: i for i, l in enumerate(label_names)}

        counts = np.bincount(
            [l for ex in split["train"]["labels"] for l in ex if l != -100],
            minlength=3,
        )
        class_weights = compute_class_weights(raw.select(train_idx)["ner_tags"])
        print(f"{name}: label counts={counts.tolist()}  weights={class_weights.tolist()}")

        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_CHECKPOINT,
            id2label=id2label,
            label2id=label2id,
        )

        args = TrainingArguments(
            output_dir=f"models/{name}",
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            num_train_epochs=20,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            save_total_limit=1,
        )
        trainer = WeightedTrainer(
            model=model,
            args=args,
            train_dataset=split["train"],
            eval_dataset=split["val"],
            data_collator=data_collator,
            compute_metrics=compute_metrics_fns[name],
            processing_class=tokenizer,
            class_weights=class_weights,
        )

        trainer.train()
        trainer.save_model(f"models/{name}/final")

        os.makedirs(f"models/{name}", exist_ok=True)
        with open(f"models/{name}/log_history.json", "w") as f:
            json.dump(trainer.state.log_history, f)

        pred_out = trainer.predict(split["test"], metric_key_prefix="test")
        print(f"{name} TEST:", {k: round(v, 3) for k, v in pred_out.metrics.items()
                               if k.split("_")[-1] in ("precision", "recall", "f1")})
        with open(f"models/{name}/test_metrics.json", "w") as f:
            json.dump(pred_out.metrics, f)
        preds = np.argmax(pred_out.predictions, axis=-1)
        gold = pred_out.label_ids
        mask = gold != -100
        pred_counts = np.bincount(preds[mask], minlength=3).tolist()
        true_counts = np.bincount(gold[mask], minlength=3).tolist()
        with open(f"models/{name}/val_counts.json", "w") as f:
            json.dump(
                {"pred": pred_counts, "true": true_counts, "labels": label_names}, f
            )


if __name__ == "__main__":
    main()
