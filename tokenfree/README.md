# Tokenizer-free language model with a free, self-updating memory

A small experiment that asks: **can a language model drop the tokenizer and get cheaper to run, without
getting worse?** Everything here trains in 10 minutes on a 4-core CPU and runs locally, so it costs nothing
to use beyond electricity. (No model's running cost is literally zero: every prediction is computation.)

## Result in one paragraph

A byte-level model (no tokenizer, no vocabulary, reads raw UTF-8 bytes) that learns **how much to trust a
free n-gram memory** reached **1.96 bits per byte** on held-out Shakespeare (1.962 and 1.964 over two seeds). A standard
tokenized (BPE) model of the same size and training time scored **2.24 / 2.25**. The memory needs no gradient
training. It is a table of byte-pattern counts that keeps updating as it reads, which is legal because each
byte is added only after it has been scored. On about a quarter of all bytes, the memory is confident enough
that the neural network could be skipped with a small loss, and that compute is nearly free.

**Honest caveat.** If you also bolt a token-level memory onto the BPE model after training, it reaches 1.97,
the same as the gated byte model. So the gain comes from the memory, not from removing the tokenizer. The
tokenizer-free model is simpler (no tokenizer to train, works on any bytes, one model instead of model + blend
tuning), but it does not beat a tokenized model that gets the same trick.

## What "bpb" means

Bits per byte: how many yes/no questions the model needs, on average, to guess each next character of text
it has never seen. 8 = blind guessing among 256 bytes, ~1 = large modern models, lower is better.

## Setup (identical for every model)

- Data: Tiny Shakespeare (`karpathy/char-rnn`), 1,115,394 raw bytes. Train = bytes `[0, 1003854)`,
  validation = `[1003854, 1115394)` (111,540 bytes).
- Score: total `-log2 p(true symbol)` over validation divided by 111,540 bytes. BPE is scored on the same bytes
  (its tokenizer is lossless, checked in code).
- Context 256 bytes (BPE: 105 tokens ≈ 256 bytes), non-overlapping windows.
- Budget: 10 minutes of wall-clock training on 4 CPU threads, AdamW lr 1e-3 cosine, batch 32, ~3.5M parameters.
- "Test half" = second half of validation; the first half is used only to fit blend weights.
  "Online, full val" = nothing is fitted on validation; blend weights are learned by gradient steps after each
  byte is scored.

## Models

| name | what it is |
|---|---|
| `bpe` | standard transformer on BPE tokens (vocab 1024, trained on the training split) |
| `byte` | same transformer on raw bytes |
| `patch` | two-level byte model: a global transformer reads 4-byte patches, a small local transformer predicts the bytes inside each patch (the MEGABYTE design). The big model runs once per 4 bytes. |
| `*mem` | network output added to the memory's log-probabilities (the net learns a correction on top of the memory) |
| `patchgate` | **the winner**: the patch model plus a one-neuron gate that decides, per byte, how much to trust the memory: `p = (1-g)·p_net + g·p_memory` |
| `_on` | trained with the strictly causal memory (counts only from earlier text), which matches how validation is scored |

## Results

| run | params | steps | model score, full val (weights frozen; mem/gate models read the online memory) | model, test half | + memory blend, test half | online blend, full val | skip network where memory conf>0.95 (share skipped), test half | eval bytes/s | gen bytes/s |
|---|---|---|---|---|---|---|---|---|---|
| bpe_d256_L4_s0 | 3.70M | 2301 | 2.235 | 2.376 | 1.993 | 1.968 | 1.992 (12%) | 42,737 | 408 |
| bpe_d256_L4_s1 | 3.70M | 2316 | 2.246 | 2.394 | 1.998 | 1.970 | 1.998 (12%) | 44,609 | 434 |
| byte_d128_L2_s0 | 0.49M | 5005 | 2.474 | 2.549 | 2.033 | 2.039 | 2.051 (24%) | 102,884 | 394 |
| byte_d256_L4_s0 | 3.35M | 1073 | 2.632 | 2.692 | 2.047 | 2.059 | 2.066 (24%) | 32,356 | 108 |
| bytemem_d128_L2_s0 | 0.49M | 4817 | 2.234 | 2.249 | 2.249 | 2.235 | 2.257 (24%) | 102,832 | 454 |
| bytemem_d256_L4_s0 | 3.35M | 1047 | 2.236 | 2.250 | 2.250 | 2.237 | 2.258 (24%) | 32,748 | 113 |
| patch_d256_L4_s0 | 3.77M | 2567 | 2.267 | 2.368 | 2.007 | 1.998 | 2.026 (24%) | 98,994 | 184 |
| patchgate_on_d256_L4_s0 | 3.77M | 2322 | 1.962 | 1.976 | 1.971 | 1.959 | 2.002 (24%) | 88,159 | 176 |
| patchgate_on_d256_L4_s1 | 3.77M | 2075 | 1.964 | 1.977 | 1.974 | 1.962 | 2.005 (24%) | 96,393 | 169 |
| patchmem_d256_L4_s0 | 3.77M | 2417 | 2.226 | 2.239 | 2.239 | 2.228 | 2.247 (24%) | 107,877 | 209 |
| patchmem_on_d256_L4_s0 | 3.77M | 2102 | 2.228 | 2.251 | 2.244 | 2.223 | 2.253 (24%) | 78,445 | 126 |

## What the scientific method turned up

1. **Raw bytes alone lose.** With the same compute, a plain byte transformer (2.63) is far worse than BPE (2.24),
   because it must run the full network on every byte. *Hypothesis confirmed.*
2. **Patching closes most of the gap.** The patch model gets 2.27, close to BPE, and reads text about 2× faster
   than BPE (99k vs 43k bytes/s). Generation without a cache is slower (184 vs 408 bytes/s), because it is still
   one network call per byte. *Confirmed, with that trade-off.*
3. **A free memory helps every model a lot.** Blending after training (test half): BPE 2.38 → 1.99, patch
   2.37 → 2.01, plain byte 2.69 → 2.05. The weakest models gain the most, but bytes do not gain more than tokens. A 0.49M-parameter byte model with the memory (2.04 online) beats the 3.7M BPE
   model without it (2.24), with 13% of the parameters.
4. **Training the network as a correction on top of the memory fails** (2.23–2.25). It is worse than simply blending.
   I guessed the cause was a mismatch between training and test memory. The control (`patchmem_on`, matched
   causal memory) also got 2.23, so **that guess was wrong**. The real issue is the form: adding log-probabilities
   lets the memory's overconfident mistakes through.
5. **A learned trust gate fixes it.** Mixing probabilities with a learned per-byte weight gave 1.96, the best single
   model, and better than blending the same architecture afterwards (2.00 online).
6. **Skipping compute.** When the memory is >95% sure (about 24% of bytes), skipping the network costs only
   ~0.02–0.04 bpb.

## Not new, and not claimed to be

Byte-level models (ByT5, CANINE), patch hierarchies (MEGABYTE, SpaceByte, Byte Latent Transformer), mixing
neural nets with count-based models (PPM, PAQ/cmix context mixing, neural cache, kNN-LM), and gated copy/memory
mixtures (pointer-sentinel) all exist. What this folder adds is a small, reproducible, equal-budget test
showing which of these pieces matter at laptop scale, including two negative results.

## Limits

One small corpus, 10-minute budgets, at most two seeds. The models are undertrained (the bpb would fall with
longer training), and the memory's advantage will shrink as models get larger. Generation speeds are measured
without a KV cache for every model.

## Reproduce

```
pip install -r requirements.txt
mkdir -p /tmp/data && curl -L -o /tmp/data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python build_memory.py                      # ~2.5 min, writes /tmp/memcache
python train.py bpe     --minutes 10
python train.py patch   --minutes 10
python train.py patchgate --mem online --minutes 10
python results.py                           # table above
```
