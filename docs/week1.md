# Week 1: Attention correctness and tensor growth

## Purpose

Validate our attention implementation and examine the logical tensor
sizes of full-sequence causal attention using synthetic FP32 inputs.

## Setup

Use the existing tiny-llm environment.

From the tiny-llm repository root:

```bash
pdm add -dG attnweft matplotlib
```

## Run

Commands assume tiny-llm and AttnWeft are sibling directories.

From the tiny-llm repository root:

```bash
for tokens in 4 8 16 32 64 128; do
  PYTHONPATH="src:." pdm run python \
    ../AttnWeft/experiments/week1_attention.py \
    --batch 1 \
    --heads 2 \
    --tokens "$tokens" \
    --head-dim 8 \
    --seed 42
done
```

## Outputs

Generated under AttnWeft/results/week1/:

- runs.csv: all completed runs and individual correctness checks.
- summary.md: automatically generated results table.
- tensor_growth.png: latest matching sequence-length comparison.
- attention_T*.png: timestamped heatmaps for successful small cases.

Repeated runs append rows. The growth plot uses the latest run per
sequence length, holding batch, heads, head dimension, dtype, and seed
fixed. Failed latest configurations are excluded from the plot.

Use --results-dir to separate experiments after changing the
implementation or environment.

## Interpretation

- Q/K/V element count: 3 × B × H × T × D.
- One score tensor: B × H × T².
- FP32 payload bytes: element count × 4.

These are logical tensor sizes, not measured GPU-memory usage.
Fused implementations may avoid materializing the score tensor.

The heatmap shows separately calculated reference probabilities.
Numerical checks against MLX validate our actual output.

This is full-sequence attention, not single-token decode.

## Attention pipeline

Q, K, and V are already projected and split into heads. Each has shape
`(B, H, T, D)`. The causal mask is added to the scaled scores before softmax
so future tokens receive zero probability.

![Week 1 causal attention pipeline](diagrams/week1_attention_flow_diagram.png)

Editable [Mermaid source](diagrams/week1_attention.md).

## Configuration

Mac chip: Apple M4 
Unified memory: 24 GB 
macOS: 26.7.1 
Python: 3.14.10 
tiny-llm commit: c5f9e926bac95f46eb029611c4095e601bb48fe7
