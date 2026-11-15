# modernbert — the package

A readable, padded, dense-attention implementation of ModernBERT. With the released weights it gives the
same outputs as the Hugging Face implementation (see the top-level [README](../README.md) for the results).

Defaults reproduce **ModernBERT-base** (22 layers, hidden 768, GeGLU 2 x 1152, vocab 50368,
149.7M parameters). Use `ModernBertPaperConfig.tiny()` for experiments.

## What is ModernBERT-specific here

- sans-position embeddings: token embedding -> LayerNorm -> dropout (positions come from RoPE)
- no bias in any linear layer or LayerNorm, except the final decoder bias
- LayerNorm eps 1e-5
- pre-norm blocks, with the first block's attention LayerNorm removed (`skip_first_prenorm`)
- alternating attention: global every 3rd layer (0, 3, 6, ...), others local with +/- 64 tokens
- RoPE theta 160,000 on global layers and 10,000 on local layers, half-split ("non-interleaved") layout
- GeGLU MLP with `intermediate_size` = width of each branch
- dropout 0.1 after the attention output projection only
- MLM head: dense -> GELU -> LayerNorm -> tied vocabulary projection (+ bias)
- "full_megatron" init: truncated normal, output projections scaled by 1/sqrt(2 * num_layers)

## File map

| File | Contents |
|---|---|
| `config.py` | `ModernBertPaperConfig` + presets `base()`, `large()`, `pretraining_phase()`, `tiny()` |
| `embeddings.py` | `ModernBertPaperEmbeddings` |
| `attention.py` | `RotaryEmbedding` (both RoPE layouts) and `ModernBertPaperSelfAttention` (local/global mask) |
| `mlp.py` | `ModernBertPaperMLP` (GeGLU) |
| `block.py` | `ModernBertPaperTransformerBlock` (pre-norm, skip-first-prenorm) |
| `initialization.py` | `init_modernbert_weights` (full_megatron) |
| `model.py` | `ModernBertPaperModel` (encoder) and `ModernBertPaperForMaskedLM` (MLM head, optional masked_prediction) |
| `classification.py` | `ModernBertPaperForSequenceClassification` (pooling, pretrained head, new classifier) |
| `pretrained.py` | `load_pretrained()`: released weights into the MLM or classification model |
| `example.py` | `build_paper_reference_example()` smoke test |
| `compare_with_hf.py` | weight mapping + numerical comparison with Hugging Face ModernBERT |

## Running

From the repository root (`pip install -r requirements.txt` first):

```bash
python -m pytest tests -q                         # 29 tests
python -c "from modernbert import build_paper_reference_example as b; c, m, o = b(); print(tuple(o['logits'].shape), round(o['loss'].item(), 4))"
python -m modernbert.compare_with_hf              # tiny random model against Hugging Face, no download
python -m modernbert.compare_with_hf --pretrained answerdotai/ModernBERT-base   # released weights, CPU
```

## Weight-name mapping to Hugging Face / reference

| Ours | HF `ModernBertForMaskedLM` |
|---|---|
| `model.embeddings.token_embedding` | `model.embeddings.tok_embeddings` |
| `model.layers.i.norm1` / `norm2` | `model.layers.i.attn_norm` / `mlp_norm` |
| `model.layers.i.attn.qkv_proj` / `out_proj` | `model.layers.i.attn.Wqkv` / `Wo` |
| `model.layers.i.mlp.gate_proj` + `up_proj` | `model.layers.i.mlp.Wi` (first half, second half) |
| `model.layers.i.mlp.down_proj` | `model.layers.i.mlp.Wo` |
| `model.norm` | `model.final_norm` |
| `head_dense` / `head_norm` | `head.dense` / `head.norm` |
| `lm_head` | `decoder` |
| `classifier` (classification model only) | new layer, not in the MLM checkpoint |

## Still simplified (on purpose)

- dense `[B, heads, S, S]` attention with an explicit mask (no FlashAttention, no unpadding, no packing)
- RoPE cos/sin recomputed every call
- the padded sequence path only; the reference trains unpadded with sequence packing
