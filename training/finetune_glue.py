"""Fine-tune the released ModernBERT-base (through our own code) on a GLUE task.

Run from the repo root, on a GPU runtime:
    python -m training.finetune_glue --task sst2
    python -m training.finetune_glue --task mnli --save checkpoints/mnli.pt
    python -m training.finetune_glue --task rte  --init-from checkpoints/mnli.pt   # paper: RTE/MRPC/STS-B start from MNLI
    python -m training.finetune_glue --task sst2 --limit 2000 --epochs 1            # quick trial run

Settings follow the paper (Table 6 for lr / weight decay / epochs) and the reference repo
(AdamW betas (0.9, 0.98), eps 1e-6, linear warmup over 10% of training then linear decay to 0,
max length 256, task batch sizes). The reported dev score is the best end-of-epoch evaluation
("early stopping"), as in the paper. Requires: pip install datasets scipy
"""

import argparse
import math
import os
import random
import time

import numpy as np
import torch

# lr / wd / epochs: paper Table 6 (base). batch: reference repo src/evals/glue_jobs.py. target: paper Table 5.
TASKS = {
    "cola": dict(keys=("sentence", None), num_labels=2, evals=("validation",), metrics=("mcc",),
                 lr=8e-5, wd=1e-6, epochs=5, batch=32, target=65.1),
    "sst2": dict(keys=("sentence", None), num_labels=2, evals=("validation",), metrics=("acc",),
                 lr=8e-5, wd=1e-5, epochs=2, batch=16, target=96.0),
    "mrpc": dict(keys=("sentence1", "sentence2"), num_labels=2, evals=("validation",), metrics=("acc", "f1"),
                 lr=5e-5, wd=5e-6, epochs=10, batch=32, target=92.2),
    "stsb": dict(keys=("sentence1", "sentence2"), num_labels=1, evals=("validation",), metrics=("spearman",),
                 lr=8e-5, wd=5e-6, epochs=10, batch=32, target=91.8),
    "qqp": dict(keys=("question1", "question2"), num_labels=2, evals=("validation",), metrics=("acc", "f1"),
                lr=5e-5, wd=5e-6, epochs=10, batch=16, target=92.1),
    "mnli": dict(keys=("premise", "hypothesis"), num_labels=3, evals=("validation_matched", "validation_mismatched"),
                 metrics=("acc",), lr=5e-5, wd=5e-6, epochs=1, batch=64, target=89.1),
    "qnli": dict(keys=("question", "sentence"), num_labels=2, evals=("validation",), metrics=("acc",),
                 lr=8e-5, wd=5e-6, epochs=2, batch=16, target=93.9),
    "rte": dict(keys=("sentence1", "sentence2"), num_labels=2, evals=("validation",), metrics=("acc",),
                lr=5e-5, wd=1e-5, epochs=3, batch=16, target=87.4),
}


# ----------------------------------------------------------------------------- metrics
def _rank(x):
    try:
        from scipy.stats import rankdata
        return rankdata(x)
    except ImportError:                       # fallback without tie handling
        r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def compute_metric(name, preds, labels):
    preds, labels = np.asarray(preds), np.asarray(labels)
    if name == "acc":
        return float((preds == labels).mean())
    if name == "f1":                          # positive class = 1 (MRPC "equivalent", QQP "duplicate")
        tp = ((preds == 1) & (labels == 1)).sum(); fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        return float(2 * tp / max(2 * tp + fp + fn, 1))
    if name == "mcc":                         # Matthews correlation (CoLA)
        tp = ((preds == 1) & (labels == 1)).sum(); tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum(); fn = ((preds == 0) & (labels == 1)).sum()
        den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        return float((tp * tn - fp * fn) / den) if den else 0.0
    if name == "pearson":
        return float(np.corrcoef(preds, labels)[0, 1])
    if name == "spearman":                    # STS-B
        return float(np.corrcoef(_rank(preds), _rank(labels))[0, 1])
    raise ValueError(name)


# ----------------------------------------------------------------------------- data
def collate(rows, pad_id, regression):
    """Dynamic padding: pad each batch only to its longest row."""
    L = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r["input_ids"])] = torch.tensor(r["input_ids"])
        mask[i, : len(r["input_ids"])] = 1
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.float if regression else torch.long)
    return ids, mask, labels


def batches(rows, batch_size, pad_id, regression, shuffle, rng=None):
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    for s in range(0, len(order), batch_size):
        yield collate([rows[i] for i in order[s: s + batch_size]], pad_id, regression)


def load_glue(task, tok, max_len, limit=None):
    """Returns (train_rows, {split: eval_rows}); each row = {"input_ids": [...], "label": x}."""
    from datasets import load_dataset
    spec = TASKS[task]
    ds = load_dataset("nyu-mll/glue", task)
    a, b = spec["keys"]

    def encode(split, n=None):
        d = ds[split] if n is None else ds[split].select(range(min(n, len(ds[split]))))
        enc = d.map(lambda x: tok(x[a], x[b], truncation=True, max_length=max_len) if b
                    else tok(x[a], truncation=True, max_length=max_len), batched=True)
        return [{"input_ids": i, "label": l} for i, l in zip(enc["input_ids"], enc["label"])]

    return encode("train", limit), {s: encode(s) for s in spec["evals"]}


# ----------------------------------------------------------------------------- training
def make_optimizer(model, lr, decoupled_wd):
    """AdamW with the paper's weight decay.

    The paper/reference use Composer's DecoupledAdamW, where weight_decay is applied directly
    (w -= wd * w per step, scaled by the schedule). torch.optim.AdamW multiplies it by lr
    (w -= lr * wd * w), so we pass wd / lr to get the same decay. Norm weights and biases
    (1-D tensors) are not decayed.
    """
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": decoupled_wd / lr}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-6)


def make_scheduler(opt, total_steps, warmup_frac=0.1):
    warm = max(1, int(total_steps * warmup_frac))
    f = lambda s: s / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


@torch.no_grad()
def evaluate(model, eval_sets, spec, pad_id, device, batch_size=64):
    was_training = model.training
    model.eval()
    regression = spec["num_labels"] == 1
    scores = {}
    for split, rows in eval_sets.items():
        preds, labels = [], []
        for ids, mask, y in batches(rows, batch_size, pad_id, regression, shuffle=False):
            logits = model(ids.to(device), attention_mask=mask.to(device))["logits"].float()
            preds += (logits.squeeze(-1) if regression else logits.argmax(-1)).tolist()
            labels += y.tolist()
        for m in spec["metrics"]:
            scores[f"{split}/{m}"] = compute_metric(m, preds, labels)
    model.train(was_training)                     # leave the model in the mode it came in
    return 100 * sum(scores.values()) / len(scores), scores   # task score = mean of its metrics, x100


def finetune(model, train_rows, eval_sets, spec, pad_id, device, lr, wd, epochs, batch_size,
             precision="auto", seed=42, save=None, log_every=50, max_steps=None):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    regression = spec["num_labels"] == 1
    steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)
    opt = make_optimizer(model, lr, wd)
    sched = make_scheduler(opt, total)

    if precision == "auto":
        precision = ("bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16") if device == "cuda" else "fp32"  # T4 -> fp16, A100/L4 -> bf16
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[precision]
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    print(f"train={len(train_rows)} rows, {total} steps, lr={lr}, wd={wd}, batch={batch_size}, precision={precision}")
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)   # e.g. checkpoints/

    model.train()
    best, step, t0 = -1e9, 0, time.time()
    history = []
    for epoch in range(1, epochs + 1):
        for ids, mask, y in batches(train_rows, batch_size, pad_id, regression, shuffle=True, rng=rng):
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype, enabled=dtype is not None):
                loss = model(ids.to(device), attention_mask=mask.to(device), labels=y.to(device))["loss"]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scale_before = scaler.get_scale()
            scaler.update()
            # With fp16 the scaler skips the optimizer step when gradients overflow (it then lowers the
            # scale). Advance the schedule only for real steps; this also removes the lr_scheduler warning.
            if scaler.get_scale() >= scale_before:
                sched.step()
            step += 1
            if step % log_every == 0:
                print(f"  step {step}/{total}  loss {loss.item():.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")
            if step >= total:
                break
        score, detail = evaluate(model, eval_sets, spec, pad_id, device)
        history.append(score)
        mark = ""
        if score > best:
            best, mark = score, "  <- best"
            if save:
                torch.save(model.state_dict(), save)
        print(f"epoch {epoch}: score {score:.2f}  " + "  ".join(f"{k}={v * 100:.2f}" for k, v in detail.items()) + mark)
        if step >= total:
            break
    return best, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--lr", type=float); ap.add_argument("--wd", type=float)
    ap.add_argument("--epochs", type=int); ap.add_argument("--batch", type=int)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--limit", type=int, help="use only the first N training rows (quick trials)")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-from", help="state_dict of a fine-tuned model (e.g. MNLI); its classifier is dropped")
    ap.add_argument("--save", help="where to save the best model's state_dict")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from modernbert import load_pretrained

    spec = TASKS[args.task]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_pretrained(args.model, task="classification", num_labels=spec["num_labels"])
    if args.init_from:
        state = {k: v for k, v in torch.load(args.init_from, map_location="cpu").items() if not k.startswith("classifier.")}
        missing = model.load_state_dict(state, strict=False).missing_keys
        assert set(missing) == {"classifier.weight", "classifier.bias"}, missing
        print(f"initialized encoder + head from {args.init_from}")
    model.to(device)

    train_rows, eval_sets = load_glue(args.task, tok, args.max_len, args.limit)
    best, _ = finetune(model, train_rows, eval_sets, spec, tok.pad_token_id, device,
                       lr=args.lr or spec["lr"], wd=args.wd if args.wd is not None else spec["wd"],
                       epochs=args.epochs or spec["epochs"], batch_size=args.batch or spec["batch"],
                       precision=args.precision, seed=args.seed, save=args.save, max_steps=args.max_steps)
    print(f"\n{args.task}: best dev score {best:.2f}   (paper, ModernBERT-base: {spec['target']})")


if __name__ == "__main__":
    main()