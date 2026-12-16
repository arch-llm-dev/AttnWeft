# Week 2: Grouped-query attention

Synthetic FP32 inputs with causal masking.
Repeated configurations retain their latest result.

## Configurations and correctness

| batch | query_heads | kv_heads | query_tokens | kv_tokens | head_dim | seed | max_abs_error | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 8 | 8 | 8 | 16 | 42 | 1.192e-07 | True |
| 1 | 8 | 4 | 8 | 8 | 16 | 42 | 2.384e-07 | True |
| 1 | 8 | 2 | 8 | 8 | 16 | 42 | 1.192e-07 | True |
| 1 | 8 | 1 | 8 | 8 | 16 | 42 | 1.788e-07 | True |

## Tensor shapes and storage

Each numbered entry corresponds to the same row above.

### Configuration 1

| tensor | shape | elements | bytes |
| --- | --- | --- | --- |
| q | (1, 8, 8, 16) | 1024 | 4096 |
| k | (1, 8, 8, 16) | 1024 | 4096 |
| v | (1, 8, 8, 16) | 1024 | 4096 |
| probabilities | (1, 8, 8, 8) | 512 | 2048 |
| output | (1, 8, 8, 16) | 1024 | 4096 |

- Query heads per KV head: 1
- Combined KV bytes: 8192
- MHA baseline KV bytes: 8192
- Combined QKV bytes: 12288
- MHA baseline QKV bytes: 12288
- KV reduction factor: 1.00x
- KV savings: 0.00%
- Total QKV savings: 0.00%

### Configuration 2

| tensor | shape | elements | bytes |
| --- | --- | --- | --- |
| q | (1, 8, 8, 16) | 1024 | 4096 |
| k | (1, 4, 8, 16) | 512 | 2048 |
| v | (1, 4, 8, 16) | 512 | 2048 |
| probabilities | (1, 8, 8, 8) | 512 | 2048 |
| output | (1, 8, 8, 16) | 1024 | 4096 |

- Query heads per KV head: 2
- Combined KV bytes: 4096
- MHA baseline KV bytes: 8192
- Combined QKV bytes: 8192
- MHA baseline QKV bytes: 12288
- KV reduction factor: 2.00x
- KV savings: 50.00%
- Total QKV savings: 33.33%

### Configuration 3

| tensor | shape | elements | bytes |
| --- | --- | --- | --- |
| q | (1, 8, 8, 16) | 1024 | 4096 |
| k | (1, 2, 8, 16) | 256 | 1024 |
| v | (1, 2, 8, 16) | 256 | 1024 |
| probabilities | (1, 8, 8, 8) | 512 | 2048 |
| output | (1, 8, 8, 16) | 1024 | 4096 |

- Query heads per KV head: 4
- Combined KV bytes: 2048
- MHA baseline KV bytes: 8192
- Combined QKV bytes: 6144
- MHA baseline QKV bytes: 12288
- KV reduction factor: 4.00x
- KV savings: 75.00%
- Total QKV savings: 50.00%

### Configuration 4

| tensor | shape | elements | bytes |
| --- | --- | --- | --- |
| q | (1, 8, 8, 16) | 1024 | 4096 |
| k | (1, 1, 8, 16) | 128 | 512 |
| v | (1, 1, 8, 16) | 128 | 512 |
| probabilities | (1, 8, 8, 8) | 512 | 2048 |
| output | (1, 8, 8, 16) | 1024 | 4096 |

- Query heads per KV head: 8
- Combined KV bytes: 1024
- MHA baseline KV bytes: 8192
- Combined QKV bytes: 5120
- MHA baseline QKV bytes: 12288
- KV reduction factor: 8.00x
- KV savings: 87.50%
- Total QKV savings: 58.33%

## Interpretation

- Sizes are logical tensor payloads, not GPU allocations.
- Explicitly repeated reference K/V arrays are excluded from underlying KV storage.
- Probability sizes describe the full logical matrix; fused attention may avoid materializing it.
- Savings use an MHA baseline with Hkv = Hq.
- No latency, bandwidth, energy, or model-quality improvement is established here.
