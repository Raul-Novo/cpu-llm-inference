# CPU LLM Inference

A small Transformer inference engine written in C.

It loads a GGUF model into normal system RAM and generates text token by token on the CPU.

There is no CUDA path and it does not use VRAM.

The project does not use PyTorch, llama.cpp, GGML, ONNX Runtime or another inference library internally.

## What it implements

- GGUF v3 parser
- GGUF metadata
- tensor loading into RAM
- F32 weights
- F16 weights
- Q4_0 weights
- Q8_0 weights
- matrix-vector multiplication
- RMSNorm
- RoPE
- causal attention
- grouped-query attention
- KV cache
- SwiGLU MLP
- token-by-token generation
- greedy sampling with temperature 0
- temperature sampling
- top-k
- top-p
- basic CPU multithreading
- a simple SentencePiece-style tokenizer

It is intentionally a small project and not a replacement for llama.cpp.

## Supported models

Right now the runtime expects:

```text
general.architecture = llama
GGUF version = 3
```

The tensor layout is the normal LLaMA-style layout:

```text
token_embd.weight
output_norm.weight
output.weight

blk.N.attn_norm.weight
blk.N.attn_q.weight
blk.N.attn_k.weight
blk.N.attn_v.weight
blk.N.attn_output.weight

blk.N.ffn_norm.weight
blk.N.ffn_gate.weight
blk.N.ffn_up.weight
blk.N.ffn_down.weight
```

`output.weight` may be missing if output weights are tied to the token embeddings.

A lot of current GGUF files use quantization formats such as Q4_K_M. Those are not implemented yet.

This program will print an error instead of silently reading an unsupported tensor type incorrectly.

## Important tokenizer limitation

The tokenizer is a basic SentencePiece-style implementation based on `tokenizer.ggml.tokens` and `tokenizer.ggml.scores`.

This is suitable for classic LLaMA/TinyLlama-style tokenizers.

It does not implement all newer tokenizer variants or chat templates.

For example, Llama 3 tokenization is different enough that it should get its own tokenizer implementation later.

## Files

```text
cpu-llm-inference/
|-- cpu_llm.c
|-- build.ps1
`-- README.md
```

## Windows build

The easiest build uses Clang:

```powershell
.\build.ps1
```

The script compiles:

```powershell
clang -O2 -std=c17 -D_CRT_SECURE_NO_WARNINGS cpu_llm.c -o cpu-llm.exe
```

Then:

```powershell
.\cpu-llm.exe model.gguf --prompt "Hello"
```

## Fedora build

```bash
gcc -O2 -std=c17 cpu_llm.c -o cpu-llm -lm -pthread
```

Then:

```bash
./cpu-llm model.gguf --prompt "Hello"
```

## Usage

```powershell
.\cpu-llm.exe .\model.gguf `
    --prompt "The meaning of life is" `
    --tokens 80 `
    --threads 8
```

More options:

```text
--tokens N
--context N
--threads N
--temperature X
--top-k N
--top-p X
--seed N
--info
```

For deterministic greedy generation:

```powershell
.\cpu-llm.exe model.gguf `
    --prompt "Hello" `
    --temperature 0
```

Only inspect a model:

```powershell
.\cpu-llm.exe model.gguf --info
```

## How the inference loop works

The program loads all supported GGUF tensors into RAM.

Generation then looks roughly like this:

```text
GGUF weights in RAM
       |
       v
token embedding
       |
       v
Transformer layer 0
       |
       v
Transformer layer 1
       |
      ...
       |
       v
RMSNorm
       |
       v
logits
       |
       v
sampling
       |
       v
next token
```

Each layer does:

```text
x
|
+--> RMSNorm
     |
     +--> Wq --> Q --> RoPE
     +--> Wk --> K --> RoPE --> KV cache
     +--> Wv --> V ---------> KV cache
                      |
                      v
                  attention
                      |
                      v
                      Wo
                      |
x <------------------+
|
+--> RMSNorm
     |
     +--> gate projection --> SiLU --+
     |                               * --> down projection
     +--> up projection --------------+
                                      |
x <-----------------------------------+
```

## Matrix multiplication

During autoregressive generation most large linear layers are matrix-vector products:

```text
y = W x
```

The code has direct implementations for:

```text
F32
F16
Q4_0
Q8_0
```

Quantized values are dequantized while the dot product is calculated.

This saves RAM compared with converting the complete model to FP32 first.

The multithreading is deliberately simple. A matrix is split into ranges of output rows and worker threads calculate separate rows.

On Windows it uses Win32 threads.

On Linux it uses pthreads.

Threads are currently created for each matrix-vector operation. That is not very efficient, but it keeps the implementation much smaller than a persistent thread pool.

## RMSNorm

For a vector `x`:

```text
scale = 1 / sqrt(mean(x^2) + epsilon)

out[i] = x[i] * scale * weight[i]
```

## RoPE

Queries and keys are rotated according to the current token position before attention.

The program uses `llama.rope.freq_base` from the GGUF metadata when it is available.

Only basic RoPE is implemented.

Long-context scaling variants are not implemented yet.

## Attention

For every query head:

```text
score[t] = dot(Q, K[t]) / sqrt(head_dim)
```

Only positions already in the KV cache are considered, so autoregressive generation is causal.

Then:

```text
softmax(scores)
```

and:

```text
output = sum(score[t] * V[t])
```

Grouped-query attention is handled by sharing a KV head between multiple query heads.

## KV cache

The cache is stored as FP32 for simplicity:

```text
key_cache[layer][position][kv_head][head_dim]
value_cache[layer][position][kv_head][head_dim]
```

That is not memory efficient.

It makes the code easier to understand, but a future improvement could store the KV cache in FP16.

The program prints an estimate of model RAM plus runtime RAM at the end.

## Sampling

The sampler supports:

```text
temperature
top-k
top-p
```

A temperature of zero selects the largest logit directly.

The top-k/top-p implementation sorts the full vocabulary each token, which is also not particularly fast.

## GGUF support

The file parser reads the GGUF container directly.

It reads:

- the `GGUF` magic
- version
- metadata key/value pairs
- tokenizer arrays
- tensor descriptions
- tensor offsets
- aligned tensor data

The tensor payload is then copied into allocated system RAM.

The parser intentionally ignores metadata that this runtime does not need.

## Why RAM instead of VRAM?

This project has no GPU backend.

For example, a Q4_0 model may occupy roughly a little over 4 bits per parameter plus block scales.

Those bytes stay in ordinary process memory.

The KV cache and temporary activations also live in RAM.

That means the practical limit is mainly:

```text
available system RAM
+
CPU speed
```

rather than GPU VRAM.

A model fitting in RAM can still be extremely slow if it is large.

## Expected performance

Do not expect llama.cpp performance.

This implementation is missing a lot of things that matter:

- SIMD kernels
- AVX2 / AVX-512
- ARM NEON
- persistent thread pool
- NUMA handling
- memory mapping
- prefetching
- cache blocking
- fused kernels
- better quantization kernels
- batch prompt processing

It is meant to show how CPU Transformer inference works.

## Current limitations

Not implemented yet:

- Q4_K / Q5_K / Q6_K
- IQ quantization formats
- Llama 3 tokenizer
- chat templates
- BPE tokenizer variants
- RoPE scaling
- YaRN
- speculative decoding
- MoE
- embeddings mode
- batch inference
- mmap
- SIMD
- proper thread pool
