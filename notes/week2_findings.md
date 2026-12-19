# Week 2 findings: Grouped-query attention and KV storage


## 1. Question being investigated

How does sharing key/value heads across query heads change attention tensor sizes and logical storage, while preserving the intended grouped-query attention computation?


## 2. Tensor shapes and head sharing

| Quantity | Shape or expression | Interpretation |
|---|---|---|
| Q | `[B, Hq, Tq, D]` | A separate query stream for every query head |
| K | `[B, Hkv, Tkv, D]` | Key streams shared within query-head groups |
| V | `[B, Hkv, Tkv, D]` | Value streams shared within query-head groups |
| Query heads per KV head | `g = Hq / Hkv` | Requires Hq to be divisible by Hkv |
| Number of query-head groups | `Hkv` | Each group shares one K head and one V head |
| Scores and probabilities | `[B, Hq, Tq, Tkv]` | Each query head still computes its own attention distribution |
| Output | `[B, Hq, Tq, D]` | Sharing KV does not reduce the output-head count |

For this implementation's contiguous head mapping, query head `h` uses KV head `floor(h / g)`. For Hq=8 and Hkv=2, query heads 0–3 share KV head 0, and query heads 4–7 share KV head 1.

The sweep includes MHA (`Hkv = Hq`), GQA (`1 < Hkv < Hq`), and MQA (`Hkv = 1`). These are configurations of head sharing; this synthetic experiment does not establish trained-model equivalence between them.

## 3. Analytical storage expectations

For element size `s` bytes, with `s = 4` for FP32:

```text
Q bytes             = B × Hq  × Tq  × D × s
K+V bytes           = 2 × B × Hkv × Tkv × D × s
MHA K+V bytes       = 2 × B × Hq  × Tkv × D × s
Q+K+V bytes         = Q bytes + K+V bytes
Probability bytes   = B × Hq × Tq × Tkv × s
Output bytes        = B × Hq × Tq × D × s

KV reduction factor = Hq / Hkv
KV savings          = 1 - Hkv / Hq
Total QKV savings   = 1 - (Q bytes + K+V bytes)
                          / (Q bytes + MHA K+V bytes)
```

The baseline holds B, Hq, Tq, Tkv, D, and dtype fixed and changes only Hkv to Hq. QKV totals exclude scores, probabilities, output, masks, temporary buffers, weights, and allocator overhead.

### Square attention sweep

Configuration: B=1, Hq=8, Tq=Tkv=8, D=16, FP32, seed=42.

| Hkv | Organization | Query heads per KV head | Q bytes | K+V bytes | Q+K+V bytes | KV savings | Total QKV savings |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | MHA | 1 | 4,096 | 8,192 | 12,288 | 0% | 0% |
| 4 | GQA | 2 | 4,096 | 4,096 | 8,192 | 50% | 33.33% |
| 2 | GQA | 4 | 4,096 | 2,048 | 6,144 | 75% | 50% |
| 1 | MQA | 8 | 4,096 | 1,024 | 5,120 | 87.5% | 58.33% |

For every row:

- Q and output have shape `[1, 8, 8, 16]`, containing 1,024 elements each.
- Probabilities have shape `[1, 8, 8, 8]`, containing 512 elements or 2,048 bytes.
- K and V each have shape `[1, Hkv, 8, 16]`.

The expected finding is that KV storage decreases linearly with Hkv, while Q, probability, and output sizes remain constant. The total QKV saving is smaller than the KV-only saving because Q is unchanged.

### Decode-shaped case

Configuration: B=1, Hq=8, Hkv=2, Tq=1, Tkv=16, D=16, FP32, seed=42.

| Quantity | Expected value |
|---|---|
| Q and output shapes | `[1, 8, 1, 16]` |
| K and V shapes | `[1, 2, 16, 16]` |
| Probability shape | `[1, 8, 1, 16]` |
| Q bytes | 512 |
| K+V bytes | 4,096 |
| Q+K+V bytes | 4,608 |
| MHA K+V bytes | 16,384 |
| MHA Q+K+V bytes | 16,896 |
| KV savings | 75% |
| Total QKV savings | 72.73% |

The single query represents absolute position 15, so it can attend to all keys at positions 0–15. More generally, the reference places queries at the final Tq positions of the Tkv-length sequence and permits key position `j` when `j <= Tkv - Tq + i` for query row `i`.

This tests a decode-shaped attention operation. It does not implement incremental cache updates or measure autoregressive decoding performance.


## 4. Architectural takeaways

1. **KV head sharing reduces logical storage.** At Hq=8 and Hkv=2, the KV payload is one quarter of the corresponding MHA payload.
2. **Attention remains query-head dependent.** Sharing KV does not shrink the probability tensor or automatically reduce the QK/AV arithmetic in this formulation.
3. **Storage savings motivate operand reuse.** A future memory subsystem could deliver one KV tile to several query heads. Whether this reduces physical memory traffic depends on tiling, buffering, scheduling, and the implementation.
4. **Prefill and decode need separate analysis.** Square attention has probability storage proportional to T². For single-query decode, that storage is proportional to Tkv, while persistent KV storage would grow with context length and layer count.
5. **A correctness reference is not a hardware benchmark.** Explicitly repeated KV tensors and reconstructed probabilities add work and storage to this harness. Its process memory or runtime would not isolate an efficient grouped-attention implementation.



