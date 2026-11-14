"""Phase B tests: classification head, pretrained loading, GLUE metrics and a tiny fine-tune.

    python -m pytest tests/test_classification.py -v
"""

import os
import random
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modernbert import ModernBertPaperConfig, ModernBertPaperForMaskedLM, ModernBertPaperForSequenceClassification  # noqa: E402
from training.finetune_glue import TASKS, compute_metric, finetune, make_optimizer  # noqa: E402


def tiny(**kw):
    return ModernBertPaperConfig.tiny(**kw)


def test_shapes_and_losses():
    for n in (1, 2, 3):
        m = ModernBertPaperForSequenceClassification(tiny(num_labels=n))
        ids = torch.randint(1, 64, (4, 10))
        y = torch.randn(4) if n == 1 else torch.randint(0, n, (4,))
        out = m(ids, labels=y)
        assert out["logits"].shape == (4, n) and torch.isfinite(out["loss"])
        assert m(ids)["loss"] is None


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_padding_does_not_change_prediction(pooling):
    torch.manual_seed(0)
    m = ModernBertPaperForSequenceClassification(tiny(classifier_pooling=pooling)).eval()
    ids = torch.randint(1, 64, (1, 8))
    padded = torch.cat([ids, torch.zeros(1, 5, dtype=torch.long)], 1)
    mask = torch.cat([torch.ones(1, 8), torch.zeros(1, 5)], 1).long()
    assert (m(ids)["logits"] - m(padded, mask)["logits"]).abs().max() < 1e-5


def test_mlm_checkpoint_fills_everything_but_classifier():
    cfg = tiny()
    mlm_state = ModernBertPaperForMaskedLM(cfg).state_dict()
    clf = ModernBertPaperForSequenceClassification(cfg)
    r = clf.load_state_dict(mlm_state, strict=False)
    assert set(r.missing_keys) == {"classifier.weight", "classifier.bias"}
    assert set(r.unexpected_keys) == {"lm_head.weight", "lm_head.bias"}
    assert torch.equal(clf.head_dense.weight, mlm_state["head_dense.weight"])


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_matches_huggingface_sequence_classification(pooling):
    transformers = pytest.importorskip("transformers")
    from modernbert.compare_with_hf import config_from_hf, hf_to_ours_state_dict
    torch.manual_seed(0)
    hf_cfg = transformers.ModernBertConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=96,
        local_attention=16, global_attn_every_n_layers=3, num_labels=3, classifier_pooling=pooling,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2)
    hf = transformers.ModernBertForSequenceClassification(hf_cfg).eval()
    hf.config._attn_implementation = "eager"
    cfg = config_from_hf(hf.config)
    ours = ModernBertPaperForSequenceClassification(cfg).eval()
    ours.load_state_dict(hf_to_ours_state_dict(hf.state_dict(), cfg))      # strict
    ids = torch.randint(5, 128, (3, 40)); mask = torch.ones_like(ids); mask[1, 25:] = 0; ids[mask == 0] = 0
    with torch.no_grad():
        diff = (ours(ids, mask)["logits"] - hf(input_ids=ids, attention_mask=mask).logits).abs().max()
    assert diff < 1e-5, diff


def test_load_pretrained_offline(monkeypatch):
    """load_pretrained with the download replaced by a tiny random Hugging Face model."""
    transformers = pytest.importorskip("transformers")
    from modernbert import load_pretrained
    torch.manual_seed(0)
    hf_cfg = transformers.ModernBertConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=96,
        local_attention=16, pad_token_id=0, bos_token_id=1, eos_token_id=2, cls_token_id=1, sep_token_id=2)
    hf = transformers.ModernBertForMaskedLM(hf_cfg)
    monkeypatch.setattr(transformers.ModernBertForMaskedLM, "from_pretrained", classmethod(lambda cls, name: hf))
    mlm = load_pretrained("offline")
    clf = load_pretrained("offline", task="classification", num_labels=3)
    assert torch.equal(clf.model.embeddings.token_embedding.weight, mlm.model.embeddings.token_embedding.weight)
    assert clf.classifier.out_features == 3


def test_metrics():
    assert compute_metric("acc", [1, 0, 1, 1], [1, 0, 0, 1]) == 0.75
    assert abs(compute_metric("f1", [1, 0, 1, 1], [1, 0, 0, 1]) - 0.8) < 1e-9
    assert compute_metric("mcc", [1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert compute_metric("mcc", [1, 1, 1, 1], [1, 0, 1, 0]) == 0.0
    assert abs(compute_metric("spearman", [1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9


def test_decoupled_weight_decay_conversion():
    m = ModernBertPaperForSequenceClassification(tiny())
    opt = make_optimizer(m, lr=8e-5, decoupled_wd=1e-5)
    assert abs(opt.param_groups[0]["weight_decay"] - 0.125) < 1e-12       # 1e-5 / 8e-5
    assert opt.param_groups[1]["weight_decay"] == 0.0                       # norms and biases


def test_tiny_finetune_learns_a_synthetic_task():
    """Label = 1 if token 7 appears in the sentence. A working loop should get well above chance."""
    torch.manual_seed(0); rng = random.Random(0)
    def row():
        ids = [1] + [rng.randint(8, 63) for _ in range(rng.randint(4, 12))] + [2]
        label = rng.random() < 0.5
        if label:
            ids[rng.randint(1, len(ids) - 2)] = 7
        return {"input_ids": ids, "label": int(label)}
    train = [row() for _ in range(400)]
    evals = {"validation": [row() for _ in range(200)]}
    spec = dict(TASKS["sst2"])
    m = ModernBertPaperForSequenceClassification(tiny(attn_out_dropout_prob=0.0))
    best, _ = finetune(m, train, evals, spec, pad_id=0, device="cpu", lr=1e-3, wd=1e-5, epochs=4, batch_size=16,
                       log_every=10_000)
    assert best > 90, best