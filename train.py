import json
import os

import torch
import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
)

from tokenizer import tokenizer, tokenized_datasets, raw_datasets
from metrics import LABEL_NAMES, compute_metrics_fns
from weighting import CLASS_WEIGHTS, WeightedTrainer
from splits import group_train_test_split

MODEL_CHECKPOINT = "PlanTL-GOB-ES/RoBERTalex"

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)


def main():
    for name, dataset in tokenized_datasets.items():
        # near-duplicate lines stay on one side, so test never has a copy in train
        train_idx, test_idx = group_train_test_split(
            raw_datasets[name]["tokens"], test_size=0.2, seed=42
        )
        split = {"train": dataset.select(train_idx), "test": dataset.select(test_idx)}

        label_names = LABEL_NAMES[name]
        id2label = {i: l for i, l in enumerate(label_names)}
        label2id = {l: i for i, l in enumerate(label_names)}

        counts = np.bincount(
            [l for ex in split["train"]["labels"] for l in ex if l != -100],
            minlength=3,
        )
        class_weights = torch.tensor(CLASS_WEIGHTS[name], dtype=torch.float)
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
        # ver
        trainer = WeightedTrainer(
            model=model,
            args=args,
            train_dataset=split["train"],
            eval_dataset=split["test"],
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

        pred_out = trainer.predict(split["test"])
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
