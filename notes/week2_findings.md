# Week 2 findings: Grouped-query attention and KV storage

## Status and evidence

Prepared on 2026-12-17. The experiment and reporting scripts are present, but no `results/week2/runs.csv` or Week 2 summary was available when this note was written. All numerical storage values below are analytical expectations, not measured hardware memory usage. Correctness outcomes and maximum errors remain pending.

Implementation: [week2_attention.py](../experiments/week2_attention.py). Reporting: [week2_reporting.py](../experiments/week2_reporting.py). Reproduction commands: [Week 2 run instructions](../docs/week2_run_instructions.md).

## 1. Question being investigated

How does sharing key/value heads across query heads change attention tensor sizes and logical storage, while preserving the intended grouped-query attention computation?

The experiment uses already projected, synthetic FP32 Q, K, and V tensors. It does not yet include model weights, token embeddings, a persistent KV cache, or text generation.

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

## 4. Correctness checks and evidence to capture

Each configuration is compared against its own reference: repeat each KV head `Hq/Hkv` times, then call MLX's fast attention implementation with an explicit additive causal mask.

| Check | Acceptance criterion | Recorded outcome |
|---|---|---|
| Output shape | Exactly `[B, Hq, Tq, D]` | Pending run |
| Finite output | Every output value is finite | Pending run |
| Reference agreement | Elementwise `allclose`, rtol=1e-4, atol=1e-5 | Pending run |
| Maximum absolute error | Record `max(abs(output - reference))`; zero is not required | Pending run |
| Input validation | Reject nonpositive dimensions, nondivisible head counts, and Tq>Tkv for this experiment | Implemented; execution checks pending |

The relative and absolute tolerances apply together to each element. Maximum absolute error is diagnostic and is not a separate fixed-threshold test in the current script.

Outputs for different Hkv values need not match: these configurations use different KV tensors and sharing patterns. The reference validates attention for a given configuration; it does not test whether changing an existing model to GQA preserves model quality.

The script reconstructs probabilities using the reference's repeated keys and explicit mask. These are reference probabilities for inspection, not intermediate tensors extracted from the grouped implementation. Uniform-key attention and future-token perturbation checks are not currently included in this Week 2 script.

## 5. Tables and figures to retain

The reporting script is configured to produce:

1. `results/week2/runs.csv`: dimensions, tensor sizes, savings, maximum error, and correctness outcomes. A repeated configuration replaces its existing row.
2. `results/week2/summary.md`: readable tables generated from the saved runs.
3. Storage sweep figures: Q/K/V payload sizes and KV-only versus total-QKV percentage savings as Hkv changes. Compare rows only when all other configuration fields match.
4. Probability CSVs: raw numerical probabilities for batch 0, query head 0. Small configurations also get a PNG containing a numerical table, not a heatmap. The CSV retains more precision than the displayed table.

For square causal attention, inspect whether future-key probabilities are zero and each probability row sums approximately to one. The first query has only one allowed key, so its reference probability row should be `[1, 0, ..., 0]`. These inspections are not additional automated checks in the current Week 2 script.

Figures use stable configuration-specific filenames and content fingerprints to skip unchanged rendering. Completed failed runs remain in the CSV but are excluded from successful-run plots. Repetition replaces the latest result rather than retaining a run history; use separate result directories when comparing code revisions.

## 6. Architectural takeaways

1. **KV head sharing reduces logical storage.** At Hq=8 and Hkv=2, the KV payload is one quarter of the corresponding MHA payload.
2. **Attention remains query-head dependent.** Sharing KV does not shrink the probability tensor or automatically reduce the QK/AV arithmetic in this formulation.
3. **Storage savings motivate operand reuse.** A future memory subsystem could deliver one KV tile to several query heads. Whether this reduces physical memory traffic depends on tiling, buffering, scheduling, and the implementation.
4. **Prefill and decode need separate analysis.** Square attention has probability storage proportional to T². For single-query decode, that storage is proportional to Tkv, while persistent KV storage would grow with context length and layer count.
5. **A correctness reference is not a hardware benchmark.** Explicitly repeated KV tensors and reconstructed probabilities add work and storage to this harness. Its process memory or runtime would not isolate an efficient grouped-attention implementation.

For AttnWeft, this provides a baseline for a later question: how can compressed KV tiles be stored, decoded, and reused across query heads without making operand delivery the bottleneck?

## 7. Limits of the current evidence

These calculations do not establish latency, throughput, DRAM traffic, peak device allocation, energy savings, compression benefit, or model accuracy. All inputs are synthetic and FP32. There is no compressed KV representation yet, and no measurements on an NVIDIA GPU, TPU, or LPU. A passing reference comparison covers only the tested cases and tolerances.

