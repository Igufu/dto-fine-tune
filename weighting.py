import numpy as np
import torch
from transformers import Trainer


def class_weights(tag_lists):
    """[O, B, I] loss weights from word-level tags: sqrt(count(O) / count(label)),
    with I capped at B (I is near-absent where spans are one word: deontic, aim).
    The earlier hand-tuned weights for deontic and attribute matched this rule;
    a heavier object weight ([1, 12, 10]) made the model tag objects everywhere."""
    c = np.bincount([t for tags in tag_lists for t in tags], minlength=3).astype(float)
    b = (c[0] / max(c[1], 1)) ** 0.5
    i = min((c[0] / max(c[2], 1)) ** 0.5, b)
    return torch.tensor([1.0, b, i], dtype=torch.float)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            weight=self.class_weights.to(logits.device),
            ignore_index=-100,
        )
        return (loss, outputs) if return_outputs else loss
