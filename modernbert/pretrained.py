"""Load the released ModernBERT weights into our own classes.

    from modernbert import load_pretrained
    mlm = load_pretrained()                                   # ModernBertPaperForMaskedLM
    clf = load_pretrained(task="classification", num_labels=2)  # ModernBertPaperForSequenceClassification

Requires `transformers` (used only to download and read the checkpoint).
"""


import torch

from .classification import ModernBertPaperForSequenceClassification
from .model import ModernBertPaperForMaskedLM


def load_pretrained(name: str = "answerdotai/ModernBERT-base", task: str = "mlm", num_labels: int = 2,
                    classifier_pooling: str | None = None, classifier_dropout: float | None = None,
                    device: str | torch.device = "cpu"):
    
    from transformers import ModernBertForMaskedLM

    # Imported here, not at module level: the package __init__ imports this file, and a module-level
    # import would make `python -m modernbert.compare_with_hf` print a RuntimeWarning.
    from .compare_with_hf import config_from_hf, hf_to_ours_state_dict
    
    hf = ModernBertForMaskedLM.from_pretrained(name)
    cfg = config_from_hf(hf.config)
    state = hf_to_ours_state_dict(hf.state_dict(), cfg)
    del hf

    if task == "mlm":
        model = ModernBertPaperForMaskedLM(cfg)
        model.load_state_dict(state)
    elif task == "classification":
        cfg.num_labels = num_labels
        if classifier_pooling is not None:
            cfg.classifier_pooling = classifier_pooling
        if classifier_dropout is not None:
            cfg.classifier_dropout = classifier_dropout
        model = ModernBertPaperForSequenceClassification(cfg)
        result = model.load_state_dict(state, strict=False)
        # Only the new task layer may be missing, and only the MLM decoder may be left over.
        assert set(result.missing_keys) == {"classifier.weight", "classifier.bias"}, result.missing_keys
        assert all(k.startswith("lm_head.") for k in result.unexpected_keys), result.unexpected_keys
    else:
        raise ValueError(f"Unknown task '{task}', task must be 'mlm' or 'classification'")
    return model.to(device)


    