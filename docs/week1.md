# Week 1: Causal attention correctness and tensor growth

## 1. Objective

Validate the tiny-llm attention implementation and understand how attention tensor sizes grow with sequence length.

By completing this exercise, we should be able to:

- Explain the shapes and operations in scaled dot-product attention.
- Verify causal behavior using numerical checks.
- Distinguish linear Q/K/V growth from quadratic score-tensor growth.
- Generate reproducible results, tables, and figures.

This experiment uses synthetic FP32 tensors. It operates on already projected Q, K, and V; it does not require token embeddings or a complete Transformer model.

## 2. Files

| File | Purpose |
|---|---|
| `experiments/week1_attention.py` | Generate inputs, call attention, and perform basic checks |
| `experiments/week1_reporting.py` | Perform additional checks and save results |
| `results/week1/` | Generated CSVs, summary, and figures |
| `notes/week1_findings.md` | Observations, interpretation, and limitations |

Run commands are provided below. Do not maintain a separate copy of these instructions.

## 3. Attention computation

The experiment computes:

```text
Scores        = (Q × transpose(K)) / sqrt(D)
Masked scores = Scores + causal mask
Probabilities = softmax(Masked scores, axis=-1)
Output        = Probabilities × V
```

The transpose swaps only the final two dimensions of K.

### Dimensions

| Tensor | Shape |
|---|---|
| Q | `[B, H, T, D]` |
| K | `[B, H, T, D]` |
| V | `[B, H, T, D]` |
| Transposed K | `[B, H, D, T]` |
| Scores | `[B, H, T, T]` |
| Causal mask | `[T, T]` |
| Probabilities | `[B, H, T, T]` |
| Output | `[B, H, T, D]` |

Where:

- B: batch size.
- H: attention-head count.
- T: sequence length.
- D: features per head.

Each query token compares with every key token. This produces the two T dimensions in the score tensor.

The `[T, T]` mask broadcasts across all batches and heads.

### Causal masking

For query position i and key position j:

```text
mask[i, j] = 0       when j <= i
mask[i, j] = -inf    when j > i
```

After softmax, future positions receive zero probability.

For T=4, the allowed attention pattern is:

```text
             Key position
             0  1  2  3

Query 0      ✓  ×  ×  ×
Query 1      ✓  ✓  ×  ×
Query 2      ✓  ✓  ✓  ×
Query 3      ✓  ✓  ✓  ✓
```

Optional visual reference:

![Week 1 attention pipeline](diagrams/week1_attention_flow_diagram.png)

## 4. Environment setup

The commands assume these sibling checkouts:

```text
Research/
├── AttnWeft/
└── tiny-llm/
```

Use the existing tiny-llm PDM environment.

```bash
cd "/Users/sohroy/Documents/Research/tiny-llm"
```

If Matplotlib is not already installed:

```bash
pdm add -dG attnweft matplotlib
```

Check the experiment's arguments:

```bash
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week1_attention.py --help
```

## 5. Run one configuration

```bash
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week1_attention.py \
  --batch 1 \
  --heads 2 \
  --tokens 4 \
  --head-dim 8 \
  --seed 42
```

Expected shapes:

```text
Q/K/V:         (1, 2, 4, 8)
Mask:          (4, 4)
Scores:        (1, 2, 4, 4)
Probabilities: (1, 2, 4, 4)
Output:        (1, 2, 4, 8)
```

All applicable correctness checks should pass. Maximum absolute error is measured and is not required to be exactly zero.

### Arguments

| Argument | Meaning | Default |
|---|---|---|
| `--batch` | Batch size | 1 |
| `--heads` | Attention-head count | 2 |
| `--tokens` | Sequence length | 4 |
| `--head-dim` | Features per head | 8 |
| `--seed` | Seed for random input generation | 42 |
| `--results-dir` | Output directory | `AttnWeft/results/week1/` |

All dimensions must be positive.

The seed makes input generation reproducible under the same setup. Record the environment and source revision as well; the seed alone does not guarantee identical results across versions or devices.

## 6. Sweep sequence length

Hold B, H, D, dtype, and seed fixed. Change only T.

```bash
(
  set -e

  for tokens in 4 8 16 32 64 128; do
    PYTHONPATH="$PWD/src:$PWD" pdm run python \
      ../AttnWeft/experiments/week1_attention.py \
      --batch 1 \
      --heads 2 \
      --tokens "$tokens" \
      --head-dim 8 \
      --seed 42
  done
)
```

The subshell stops the sweep if a command fails.

Also test T=1:

```bash
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week1_attention.py \
  --batch 1 \
  --heads 2 \
  --tokens 1 \
  --head-dim 8 \
  --seed 42
```

For T=1, the future-token invariance check reports `SKIP` because no future token exists.

## 7. Correctness checks

| Check | What it verifies |
|---|---|
| `shape_ok` | Output shape equals `[B, H, T, D]` |
| `finite_ok` | Output contains no NaNs or infinities |
| `reference_ok` | Output agrees with MLX fast attention |
| `row_sums_ok` | Separately reconstructed probability rows sum approximately to one |
| `first_token_ok` | The first output equals the first V vector |
| `uniform_attention_ok` | Identical keys produce the causal prefix mean of V |
| `future_invariance_ok` | Changing future K/V leaves earlier outputs unchanged |

### Reference comparison

The tiny-llm output is compared against:

```python
mx.fast.scaled_dot_product_attention(...)
```

Both receive the same Q, K, V, scale, and causal mask.

Output comparisons use:

```text
rtol = 1e-4
atol = 1e-5
```

Probability row-sum checks use:

```text
rtol = 1e-5
atol = 1e-6
```

Maximum absolute error is also recorded:

```text
max(abs(output - reference))
```

The elementwise tolerance check determines reference agreement; maximum absolute error is a diagnostic.

### Identical-key check

Within each batch and head, every key position is replaced with the same key vector.

For a given query, all allowed key scores are then equal. Causal attention should therefore produce:

```text
output[i] = mean(V[0], ..., V[i])
```

This checks the actual attention function against an analytically known result.

### Future-token invariance check

For T >= 2:

1. Choose a cutoff near the middle of the sequence.
2. Keep Q unchanged.
3. Modify K and V at positions starting at the cutoff.
4. Recompute attention.
5. Compare outputs before the cutoff.

Earlier outputs should remain unchanged within numerical tolerance.

This tests causality directly at the Q/K/V level. A complete model or input embedding tensor X is not required.

### Lazy evaluation

MLX can defer execution while array operations build a computation graph.

The experiment uses `mx.eval(...)` to materialize the relevant results before inspecting them. This script is not a timing benchmark.

## 8. Quantities recorded

The reporting script records configuration fields, correctness outcomes, errors, and analytical payload sizes.

```text
Combined Q/K/V elements = 3 × B × H × T × D
One score tensor        = B × H × T²

Q/K/V payload bytes     = 3 × B × H × T × D × 4
Score payload bytes     = B × H × T² × 4
```

FP32 uses four bytes per element.

These values describe logical tensor payloads. They do not measure peak GPU allocation or memory traffic.

### Expected values for the default sweep

For B=1, H=2, D=8:

| T | Combined Q/K/V elements | One score tensor elements | Q/K/V bytes | Score bytes |
|---:|---:|---:|---:|---:|
| 4 | 192 | 32 | 768 | 128 |
| 8 | 384 | 128 | 1,536 | 512 |
| 16 | 768 | 512 | 3,072 | 2,048 |
| 32 | 1,536 | 2,048 | 6,144 | 8,192 |
| 64 | 3,072 | 8,192 | 12,288 | 32,768 |
| 128 | 6,144 | 32,768 | 24,576 | 131,072 |

Doubling T doubles the Q/K/V payload and quadruples one score tensor's payload.

The probability tensor has the same shape as the score tensor. The plotted score curve represents one tensor, not combined score-plus-probability storage.

## 9. Generated outputs

Outputs are saved under `results/week1/` by default.

### Run table

`runs.csv` contains:

- Configuration and UTC timestamp.
- Output shape.
- Logical tensor element counts and payload sizes.
- Reference maximum absolute error.
- Individual correctness checks.
- Additional-check errors and perturbation cutoff.
- Overall pass status.

A configuration is identified by:

```text
batch, heads, tokens, head_dim, dtype, seed
```

Running the same configuration updates its existing row. Existing duplicate configurations are consolidated, retaining the last recorded result.

The CSV retains the latest result per configuration, rather than a history of repeated trials.

### Readable summary

`summary.md` provides a compact table of saved results.

Historical rows that lack the additional checks are marked `NOT_RUN` and require a rerun before being treated as passing.

### Tensor-growth plot

Example filename:

```text
tensor_growth_B1_H2_D8_float32_seed42.png
```

The plot compares:

- Combined Q/K/V element count.
- One attention-score tensor's element count.

It includes only passing rows with matching B, H, D, dtype, and seed.

### Numerical probability exports

Example filenames:

```text
probabilities_B1_H2_D8_float32_seed42_T4.csv
probabilities_B1_H2_D8_float32_seed42_T4.png
```

These show probabilities after causal masking and softmax for batch 0, head 0.

- CSV: numerical values for every supported sequence length, without intentional decimal rounding.
- PNG: a numerical table for T <= 32, displayed to four significant digits.
- For T > 32, only the probability CSV is retained.

The PNG is a table of numbers, not a heatmap.

These probabilities are reconstructed separately for inspection. They are not extracted from inside the tiny-llm function.

### Repeated runs and unchanged figures

Figures use stable filenames and `.sha256` content fingerprints.

- Unchanged figure content reuses the existing PNG.
- Changed content regenerates the corresponding figure.
- A new sequence length can update the shared tensor-growth plot.
- Repeated configurations still execute the experiment and update the run record.
- Known legacy heatmap filenames are removed by the reporter.

Completed failed numerical checks are recorded, and failed configurations are excluded from successful-result plots. Exceptions before reporting may prevent a run record from being written.

## 10. Separate experiments across revisions

The CSV configuration key does not include the code revision or environment.

Use a different results directory when comparing implementations or environments:

```bash
PYTHONPATH="$PWD/src:$PWD" pdm run python \
  ../AttnWeft/experiments/week1_attention.py \
  --batch 1 \
  --heads 2 \
  --tokens 32 \
  --head-dim 8 \
  --seed 42 \
  --results-dir ../AttnWeft/results/week1_revision_b
```

Run experiments sequentially; the CSV updater does not coordinate concurrent writers.


## 11. Scope and next step

This exercise validates small synthetic cases of full-sequence causal attention.

It does not measure inference latency, physical memory traffic, energy, or trained-model quality. Fused attention implementations may avoid materializing the full score and probability tensors.

Week 2 extends this baseline to grouped-query attention:

```text
Week 1:
Hq = Hkv = H

Week 2:
Hq may be greater than Hkv
```

The next question is how sharing KV heads changes logical storage while each query head retains its own attention distribution.

## Configuration

Mac chip: Apple M4 
Unified memory: 24 GB 
macOS: 26.7.1 
Python: 3.14.10 
tiny-llm commit: c5f9e926bac95f46eb029611c4095e601bb48fe7
