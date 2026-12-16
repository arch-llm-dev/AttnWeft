# Week 2: Grouped-query attention and storage analysis

## Objective

Validate the grouped-attention implementation in tiny-llm and quantify how changing the number of KV heads affects logical tensor storage.

This experiment uses synthetic FP32 inputs. It compares each configuration against an MLX reference with explicitly repeated KV heads. It does not measure inference latency, physical memory traffic, energy, or trained-model quality.


Use the existing tiny-llm PDM environment on the Apple Silicon Mac. The environment must include MLX and Matplotlib. If Matplotlib is missing, install it from the tiny-llm repository root:

```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
pdm add -dG attnweft matplotlib
```

The commands below run from the tiny-llm root. `PYTHONPATH` makes the local, completed tiny-llm source available; Python finds `week2_reporting.py` beside the experiment script.

## 1. Check the command-line interface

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

## 2. Run one GQA configuration first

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

Four query heads share each KV head. Confirm that `shape_ok`, `finite_ok`, and `reference_ok` all report `PASS` before continuing. The maximum absolute error is measured; it is not required to be exactly zero.

## 3. Sweep the KV-head count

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

The subshell stops on the first failed command without exiting the parent interactive shell.

Expected analytical storage:

| Hkv | Organization | Query heads per KV head | Q bytes | K+V bytes | Q+K+V bytes | KV savings | Total QKV savings |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | MHA | 1 | 4,096 | 8,192 | 12,288 | 0% | 0% |
| 4 | GQA | 2 | 4,096 | 4,096 | 8,192 | 50% | 33.33% |
| 2 | GQA | 4 | 4,096 | 2,048 | 6,144 | 75% | 50% |
| 1 | MQA | 8 | 4,096 | 1,024 | 5,120 | 87.5% | 58.33% |

For every row, the probability tensor has 512 elements and the expected output has 1,024 elements. Each configuration must match its own repeated-KV reference; outputs from different Hkv configurations are not expected to match one another.

## 4. Run a decode-shaped case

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

## 5. Check input validation

Run each command separately. Both should be rejected by argument validation with a nonzero exit status, before writing results.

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

These check the experiment's command-line validation, not every validation path in the grouped-attention function itself.

## Correctness checks and causal convention

| Check | Requirement |
|---|---|
| `shape_ok` | Output shape is `[B, Hq, Tq, D]` |
| `finite_ok` | Output contains no NaN or infinite values |
| `reference_ok` | Output agrees with MLX using repeated KV heads, with `rtol=1e-4` and `atol=1e-5` |

The repeat count is Hq / Hkv. For example, Hq=4 and Hkv=2 gives repeated KV-head order `[KV0, KV0, KV1, KV1]`.

For rectangular causal attention, query row i corresponds to absolute position `Tkv - Tq + i`. Key j is allowed when `j <= Tkv - Tq + i`. The implementation receives `mask="causal"`; the reference receives an independently constructed additive mask using this convention.

The current Week 2 script runs these three basic checks. It does not yet repeat Week 1's identical-key or future-perturbation behavioral checks for grouped attention.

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

Numerical probability PNGs are created only when both Tq and Tkv are at most 32. Larger successful cases still export probability CSVs. Query head 0 uses KV head 0 under the contiguous grouping convention.

The probability matrix is calculated separately for inspection; it is not extracted from the grouped-attention function. The numerical output comparison validates the actual implementation.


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

The FP32 MHA baseline uses the same B, Hq, Tq, Tkv, and D, changing only Hkv to Hq. Q storage, probability dimensions, and output dimensions therefore remain fixed during this sweep. Total QKV savings are smaller than KV-only savings because Q does not shrink.

These are logical tensor payloads. Reference-only repeated KV tensors, allocation overhead, model weights, and other model intermediates are excluded. This is not yet a total-model KV-cache calculation across layers. The full logical probability matrix may be avoided by fused implementations.

## Reproducibility and findings

Before changing implementations, preserve the relevant source and results with a commit or a separate results directory. Record both commit IDs and any uncommitted changes:

```bash
git -C "/Users/sohroy/Documents/Research/AttnWeft" rev-parse HEAD
git -C "/Users/sohroy/Documents/Research/AttnWeft" status --short
git -C "/Users/sohroy/Documents/Research/tiny-llm" rev-parse HEAD
git -C "/Users/sohroy/Documents/Research/tiny-llm" status --short
pdm run python --version
pdm run python -c 'from importlib.metadata import version; print({name: version(name) for name in ("mlx", "matplotlib")})'
```

The PDM commands assume the tiny-llm working directory. Record hardware and seed alongside the versions. A seed supports reproducible inputs within a matching environment; do not assume bitwise-identical results across all library/hardware versions.


## References

- [tiny-llm grouped-query attention exercises](https://skyzh.github.io/tiny-llm/week1-03-gqa.html)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

AttnWeft Week 2 uses selected exercises from tiny-llm Week 1; the project and course schedules are not equivalent.
