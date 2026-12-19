# Week 2: Grouped-query attention and storage analysis

## Objective

Validate the grouped-attention implementation in tiny-llm and quantify how changing the number of KV heads affects logical tensor storage.


```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
pdm add -dG attnweft matplotlib
```

The commands below run from the tiny-llm root. `PYTHONPATH` makes the local, completed tiny-llm source available; Python finds `week2_reporting.py` beside the experiment script.

##  Check the command-line interface

```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week2_attention.py --help
```

| Argument | Meaning | Default |
|---|---|---|
| `--batch` | Batch size, B | `1` |
| `--query-heads` | Query-head count, Hq | `8` |
| `--kv-heads` | Key/value-head count, Hkv | `2` |
| `--query-tokens` | Query sequence length, Tq | `8` |
| `--kv-tokens` | Key/value sequence length, Tkv | Follows Tq when omitted |
| `--head-dim` | Features per head, D | `16` |
| `--seed` | Random-input seed | `42` |
| `--results-dir` | Output directory | AttnWeft `results/week2/` |

`--heads` aliases `--query-heads`; `--tokens` aliases `--query-tokens`. All dimensions must be positive, Hq must be divisible by Hkv, and this causal experiment requires Tq <= Tkv.

##  Run one GQA configuration first

```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week2_attention.py \
  --batch 1 \
  --query-heads 8 \
  --kv-heads 2 \
  --query-tokens 8 \
  --kv-tokens 8 \
  --head-dim 16 \
  --seed 42
```

Expected shapes:

```text
Q:             (1, 8, 8, 16)
K:             (1, 2, 8, 16)
V:             (1, 2, 8, 16)
Probabilities: (1, 8, 8, 8)
Output:        (1, 8, 8, 16)
```



##  Sweep the KV-head count

Hold B, Hq, Tq, Tkv, D, dtype, and seed fixed. Change only Hkv:

```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
(
  set -e
  for kv_heads in 8 4 2 1; do
    PYTHONPATH="$PWD/src:$PWD" pdm run python \
      ../AttnWeft/experiments/week2_attention.py \
      --batch 1 \
      --query-heads 8 \
      --kv-heads "$kv_heads" \
      --query-tokens 8 \
      --kv-tokens 8 \
      --head-dim 16 \
      --seed 42
  done
)
```


Aanalytical storage:

| Hkv | Organization | Query heads per KV head | Q bytes | K+V bytes | Q+K+V bytes | KV savings | Total QKV savings |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | MHA | 1 | 4,096 | 8,192 | 12,288 | 0% | 0% |
| 4 | GQA | 2 | 4,096 | 4,096 | 8,192 | 50% | 33.33% |
| 2 | GQA | 4 | 4,096 | 2,048 | 6,144 | 75% | 50% |
| 1 | MQA | 8 | 4,096 | 1,024 | 5,120 | 87.5% | 58.33% |



##  Decode-shaped case

```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week2_attention.py \
  --batch 1 \
  --query-heads 8 \
  --kv-heads 2 \
  --query-tokens 1 \
  --kv-tokens 16 \
  --head-dim 16 \
  --seed 42
```

Expected shapes:

```text
Q:             (1, 8, 1, 16)
K/V:           (1, 2, 16, 16)
Probabilities: (1, 8, 1, 16)
Output:        (1, 8, 1, 16)
```

The query corresponds to absolute position 15, so it can attend to all 16 available keys. This exercises decode-shaped attention; it does not implement a persistent KV cache or a token-generation loop.

The square and decode-shaped cases produce separate storage plots because the reporter holds Tq and Tkv fixed within each KV-head sweep. To obtain a complete decode-shaped sweep, repeat Step 3 with `--query-tokens 1 --kv-tokens 16`.

##  Check input validation

 Both should be rejected by argument validation with a nonzero exit status, before writing results.

Invalid grouping:

```bash
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week2_attention.py \
  --query-heads 8 --kv-heads 3
```

Invalid causal sequence lengths:

```bash
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week2_attention.py \
  --query-tokens 8 --kv-tokens 4
```



## Correctness checks and causal convention

| Check | Requirement |
|---|---|
| `shape_ok` | Output shape is `[B, Hq, Tq, D]` |
| `finite_ok` | Output contains no NaN or infinite values |
| `reference_ok` | Output agrees with MLX using repeated KV heads, with `rtol=1e-4` and `atol=1e-5` |

The repeat count is Hq / Hkv. For example, Hq=4 and Hkv=2 gives repeated KV-head order `[KV0, KV0, KV1, KV1]`.

For rectangular causal attention, query row i corresponds to absolute position `Tkv - Tq + i`. Key j is allowed when `j <= Tkv - Tq + i`. The implementation receives `mask="causal"`; the reference receives an independently constructed additive mask using this convention.



## Generated reports

All paths below are relative to `results/week2/` unless `--results-dir` overrides it.

| File | Contents |
|---|---|
| `runs.csv` | Configurations, tensor shapes, element counts, bytes, savings, numerical error, and individual checks |
| `summary.md` | Generated correctness table and per-configuration tensor/storage tables |
| `storage_sweep_*.png` | Stacked Q/K/V storage and KV/QKV savings relative to MHA |
| `probabilities_*.csv` | Numerical reference probabilities for batch 0, query head 0, without intentional display rounding |
| `probabilities_*.png` | The same reference probabilities displayed as numbers in a table, to four significant digits; not a heatmap |
| `*.sha256` | Plot-data fingerprints used to reuse unchanged PNGs |




## Storage formulas

For FP32, s = 4 bytes per element:

```text
Q elements             = B * Hq  * Tq  * D
K elements             = B * Hkv * Tkv * D
V elements             = B * Hkv * Tkv * D
Probability elements   = B * Hq  * Tq  * Tkv
Expected output elements = B * Hq * Tq * D

KV bytes               = 2 * B * Hkv * Tkv * D * s
MHA baseline KV bytes  = 2 * B * Hq  * Tkv * D * s
QKV bytes              = Q bytes + KV bytes
MHA baseline QKV bytes = Q bytes + MHA baseline KV bytes

KV reduction factor    = Hq / Hkv
KV savings (%)         = 100 * (1 - Hkv / Hq)
QKV savings (%)        = 100 * (1 - QKV bytes / MHA baseline QKV bytes)
```



## References

- [tiny-llm grouped-query attention exercises](https://skyzh.github.io/tiny-llm/week1-03-gqa.html)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

