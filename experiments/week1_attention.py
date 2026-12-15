import argparse
import math
from pathlib import Path

from week1_reporting import save_results

import mlx.core as mx

from tiny_llm.attention import scaled_dot_product_attention_simple


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "--results-dir",
    type=Path,
    default=(
        Path(__file__).resolve().parents[1]
        / "results"
        / "week1"
        ),
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    B, H, T, D = (
        args.batch,
        args.heads,
        args.tokens,
        args.head_dim,
    )

    if min(B, H, T, D) <= 0:
        parser.error("All dimensions must be positive.")

    mx.random.seed(args.seed)

    # Already projected Q/K/V, with heads separated.
    shape = (B, H, T, D)
    q = mx.random.normal(shape=shape).astype(mx.float32)
    k = mx.random.normal(shape=shape).astype(mx.float32)
    v = mx.random.normal(shape=shape).astype(mx.float32)

    # Additive causal mask: 0 for allowed positions, -inf for future.
    positions = mx.arange(T)
    future = positions[None, :] > positions[:, None]
    mask = mx.where(future, -float("inf"), 0.0).astype(mx.float32)

    scale = 1.0 / math.sqrt(D)

    # From TinyLLM.
    output = scaled_dot_product_attention_simple(
        q, k, v, scale=scale, mask=mask
    )

    # Independent library implementation for comparison.
    expected = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=mask
    )

    # Expose the intermediate shapes for learning and analysis.
    scores = mx.matmul(q, mx.swapaxes(k, -1, -2)) * scale
    probabilities = mx.softmax(scores + mask, axis=-1)

    # MLX evaluates lazily; force these computations to complete.
    mx.eval(output, expected, scores, probabilities)

    max_error = mx.max(mx.abs(output - expected)).item()

    print(f"Configuration: B={B}, H={H}, T={T}, D={D}")
    print(f"Q/K/V:         {q.shape}")
    print(f"Mask:          {mask.shape}")
    print(f"Scores:        {scores.shape}")
    print(f"Probabilities: {probabilities.shape}")
    print(f"Output:        {output.shape}")
    print(f"Max abs error: {max_error:.3e}")

    checks = {
        "shape_ok": output.shape == shape,
        "finite_ok": bool(
            mx.all(mx.isfinite(output)).item()
        ),
        "reference_ok": bool(
            mx.allclose(
                output,
                expected,
                rtol=1e-4,
                atol=1e-5,
            ).item()
        ),
        "row_sums_ok": bool(
            mx.allclose(
                mx.sum(probabilities, axis=-1),
                mx.ones((B, H, T)),
                rtol=1e-5,
                atol=1e-6,
            ).item()
        ),
        "first_token_ok": bool(
            mx.allclose(
                output[:, :, 0, :],
                v[:, :, 0, :],
                rtol=1e-4,
                atol=1e-5,
            ).item()
        ),
    }

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    # Record results before stopping on a failed numerical check.
    passed = save_results(
    args=args,
    output=output,
    probabilities=probabilities,
    max_error=max_error,
    checks=checks,
    q=q,
    k=k,
    v=v,
    attention_fn=scaled_dot_product_attention_simple,
   )

    if not passed:
        raise SystemExit("One or more correctness checks failed.")

    print("All applicable checks passed.")


if __name__ == "__main__":
    main()