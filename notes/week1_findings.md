# Week 1: Attention correctness and tensor growth

## Objective

Validate my scaled dot-product attention implementation against MLX
and examine tensor-size growth in full-sequence causal attention.

## Experimental setup

Fixed configuration:
- Batch: 1
- Heads: 2
- Head dimension: 8
- Dtype: FP32
- Seed: 42

Variable:
- Token count: 4, 8, 16, 32, 64, 128

## Correctness results

See ../results/week1/summary.md and runs.csv.

- Configurations passed:
- Configurations failed:
- Largest maximum absolute output error:
- Explanation of any failures:

Checks:
1. Output shape is [B, H, T, D].
2. Output values are finite.
3. Output agrees with MLX within the selected tolerances.
4. Separately calculated probability rows sum approximately to one.
5. The first causal-attention output equals the first value vector.

## Tensor-growth findings

Insert the generated tensor-growth figure here.

- Combined Q/K/V elements: 3BHTD.
- One score tensor: BHT².
- When T doubled, Q/K/V elements changed by:
- When T doubled, score elements changed by:
- My explanation:


## Limitations

- Inputs are synthetic random tensors, not trained-model activations.
- Only the listed configurations and seed were tested.
- Tensor sizes are analytical, not measured GPU allocations.
- Latency, bandwidth, energy, and model quality were not measured.
- Probabilities are calculated separately for inspection.
- This is full-sequence attention; single-token decode has a
  different score shape.
