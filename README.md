# ModernBERT, reimplemented from scratch

A compact, readable PyTorch reimplementation of [ModernBERT](https://arxiv.org/abs/2412.13663) that I wrote by hand to learn the architecture piece by piece, checking it against the released model at every step.

The code loads the released `answerdotai/ModernBERT-base` weights into its own classes and produces the same outputs as the Hugging Face implementation.

## How I built it

**The model is hand-written.** I typed every file of the core model myself, one module at a time, while working through the paper and the reference implementation: the configuration, the embeddings, rotary position embeddings, the local/global attention mask, the GeGLU feed-forward layer, the Transformer block, the weight initialization and the masked-language-model head (`modernbert/`). Writing it out line by line, getting things wrong and tracking the bugs down was the point of the project.

**I verified it myself.** I ran every check and experiment on Colab, read the outputs, and compared them with the paper: the bit-identical match against Hugging Face, the layer-by-layer comparison, the probes, and the SST-2 fine-tuning runs.

**I used an AI assistant as a tutor and reviewer.** Claude (Anthropic) audited my code against the reference implementation, explained concepts I was stuck on, and pointed out bugs for me to fix. It also drafted most of the supporting tooling: the comparison and benchmark scripts, the classification head and GLUE fine-tuning script, the test suite, I reviewed, integrated and ran all of it.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MohammedAlyobi/modernbert-reimplementation/blob/main/notebooks/modernbert_colab.ipynb)

The notebook runs everything below on a free Colab T4 and is stored with its outputs.

## Results

| Check | Result |
|---|---|
| Outputs vs Hugging Face ModernBERT-base (GPU, fp32, real text up to 821 tokens) | bit-identical hidden states and logits; same masked-word loss (1.8336) and accuracy (71.43%) |
| Gradients vs Hugging Face | worst relative difference 1.6e-5 over 159 parameter tensors |
| Same comparison on CPU | relative difference ≤ 5.3e-5 (floating-point rounding) |
| Parameters | 149.66M for base (paper: 149M), 395.88M for large (paper: 395M) |
| Tests | 29 passing |
| GLUE SST-2 fine-tuning, dev accuracy | 95.18, 94.95 and 94.84 in three runs (paper: 96.0) |
| Long context | recalls a fact with 6,400 tokens of filler between the fact and the question |

SST-2 is about one point below the paper. The paper reports the best run of a hyperparameter sweep with early stopping; these are single runs with its published settings. The other GLUE tasks have not been run yet.

## What is implemented

- Token embeddings without position embeddings; positions come from RoPE inside attention
- Pre-norm Transformer blocks, with the first block's attention LayerNorm removed
- No bias in linear layers or LayerNorms, except the final vocabulary projection
- Alternating attention: global every third layer, local (±64 tokens) on the others, with separate RoPE theta (160,000 and 10,000)
- GeGLU feed-forward layers
- Masked-language-model head with tied embeddings, and an option to score only the masked positions
- ModernBERT's weight initialization
- A sequence-classification model and GLUE fine-tuning with the paper's hyperparameters
- Loading of the released weights, and comparison scripts against Hugging Face

What is not here yet: attention is the plain dense kind, so cost grows quickly with length (about 1.3 s and 2.3 GB for one 4,096-token sequence on a T4). There is no FlashAttention, unpadding or sequence packing, and no pretraining pipeline. Loading ModernBERT-large is written but has not been run.

## Quick start

```bash
git clone https://github.com/MohammedAlyobi/modernbert-reimplementation.git
cd modernbert-reimplementation
pip install -r requirements.txt

python -m pytest tests -q                  # 29 passed
python -m modernbert.compare_with_hf       # tiny random model vs Hugging Face, no download: MATCH
python -m evaluation.benchmark_vs_hf       # released weights vs Hugging Face (600 MB download, GPU recommended): PASS
```

### Fill in a masked word

```python
import torch
from transformers import AutoTokenizer
from modernbert import load_pretrained

name = "answerdotai/ModernBERT-base"
tok = AutoTokenizer.from_pretrained(name)
model = load_pretrained(name).eval()          # released weights in this repo's own model

enc = tok("The capital of France is [MASK].", return_tensors="pt")
with torch.no_grad():
    logits = model(enc["input_ids"], enc["attention_mask"])["logits"]
pos = (enc["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0]
print([tok.decode([int(i)]) for i in logits[0, pos].topk(5).indices])
# [' Paris', ' Lyon', ' Nancy', ' Nice', ' Orleans']
```

### Build a model from a config

```python
from modernbert import ModernBertPaperConfig, ModernBertPaperForMaskedLM

config = ModernBertPaperConfig.tiny()         # also .base(), .large(), or any field overridden
model = ModernBertPaperForMaskedLM(config)
```

### Fine-tune and classify

```bash
python -m training.finetune_glue --task sst2 --save checkpoints/sst2.pt     # about 22 minutes on a T4
```

```python
import torch
from transformers import AutoTokenizer
from modernbert import load_pretrained

tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
clf = load_pretrained(task="classification", num_labels=2)
clf.load_state_dict(torch.load("checkpoints/sst2.pt", map_location="cpu"))
clf.eval()

enc = tok(["A wonderful, heartfelt film.", "A boring waste of two hours."], return_tensors="pt", padding=True)
with torch.no_grad():
    print(clf(enc["input_ids"], enc["attention_mask"])["logits"].softmax(-1))   # columns: negative, positive
```

`training/finetune_glue.py` has settings for all eight GLUE tasks (`--task cola|sst2|mrpc|stsb|qqp|mnli|qnli|rte`).

## Repository layout

```
modernbert/                 the package
  config.py                 every architectural number and switch, plus presets
  embeddings.py             token embeddings + LayerNorm
  attention.py              RoPE and self-attention with the local/global mask
  mlp.py                    GeGLU feed-forward
  block.py                  one pre-norm Transformer layer
  model.py                  encoder and masked-language-model head
  classification.py         sequence-classification model
  initialization.py         weight initialization
  pretrained.py             load_pretrained(): released weights into these classes
  compare_with_hf.py        weight-name mapping and a quick comparison with Hugging Face
evaluation/benchmark_vs_hf.py   outputs, predictions, loss, gradients and speed vs Hugging Face
training/finetune_glue.py       GLUE fine-tuning
tests/                          29 tests
notebooks/modernbert_colab.ipynb   everything end to end, with stored outputs
```

`modernbert/README.md` has the file-by-file map and the weight-name mapping to the Hugging Face checkpoint.

## How it was checked

1. **Unit tests** for each part: shapes, RoPE properties, the attention mask against the FlashAttention window definition, padding invariance, gradients, initialization scales, and the classification model against Hugging Face's.
2. **Same weights, same inputs:** the released weights are loaded into both implementations and compared on real text, including inputs longer than the local attention window. On a GPU the outputs are bit-identical; on a CPU they differ only by rounding.
3. **Layer by layer:** the difference after every layer stays at rounding level, with no jump at local or global layers.
4. **Training:** gradients match Hugging Face's, a tiny model trained from scratch memorizes its data, and SST-2 fine-tuning lands within about a point of the paper.

## Next steps

- The remaining GLUE tasks, and more SST-2 seeds
- A data pipeline (tokenizer, 30% masking, packing) and a small pretraining run
- Faster attention: `scaled_dot_product_attention`, then unpadding

## Credits

- Paper: Warner et al., *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference*, [arXiv:2412.13663](https://arxiv.org/abs/2412.13663)
- Reference implementation: [AnswerDotAI/ModernBERT](https://github.com/AnswerDotAI/ModernBERT)
- Released weights: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)

This is an independent learning project and is not affiliated with the ModernBERT authors.
