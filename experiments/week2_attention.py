import argparse
import math
from pathlib import Path

import mlx.core as mx

from tiny_llm.attention import (
    scaled_dot_product_attention_grouped,
)
from week2_reporting import save_results


def main():
    parser = argparse.ArgumentParser(
        description="Validate GQA and report tensor/storage sizes."
    )

    parser.add_argument("--batch", type=int, default=1)

    parser.add_argument(
        "--query-heads",
        "--heads",
        dest="query_heads",
        type=int,
        default=8,
    )
    parser.add_argument("--kv-heads", type=int, default=2)

    parser.add_argument(
        "--query-tokens",
        "--tokens",
        dest="query_tokens",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--kv-tokens",
        type=int,
        default=None,
        help="Defaults to --query-tokens.",
    )

    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "results"
            / "week2"
        ),
    )

    args = parser.parse_args()

    if args.kv_tokens is None:
        args.kv_tokens = args.query_tokens

    B = args.batch
    Hq = args.query_heads
    Hkv = args.kv_heads
    Tq = args.query_tokens
    Tkv = args.kv_tokens
    D = args.head_dim

    if min(B, Hq, Hkv, Tq, Tkv, D) <= 0:
        parser.error("All dimensions must be positive.")

    if Hq % Hkv != 0:
        parser.error(
            "--query-heads must be divisible by --kv-heads."
        )

    
    if Tq > Tkv:
        parser.error(
            "Causal attention requires query-tokens <= kv-tokens."
        )

    mx.random.seed(args.seed)

    q = mx.random.normal(
        shape=(B, Hq, Tq, D)
    ).astype(mx.float32)

    k = mx.random.normal(
        shape=(B, Hkv, Tkv, D)
    ).astype(mx.float32)

    v = mx.random.normal(
        shape=(B, Hkv, Tkv, D)
    ).astype(mx.float32)

    scale = 1.0 / math.sqrt(D)

    ##KV is broadcast here and not repeated to enable reuse of the same KV for multiple query heads. This is a common optimization to save memory BW.
    output = scaled_dot_product_attention_grouped(
        q,
        k,
        v,
        scale=scale,
        mask="causal",
    )

    # Correctness reference: explicitly repeat KV heads.
    repeats = Hq // Hkv
    k_repeated = mx.repeat(k, repeats, axis=1)
    v_repeated = mx.repeat(v, repeats, axis=1)

    # Shifted causal mask.
    #
    # Example Tq=1, Tkv=8:
    # the single query represents position 7, so all 8 keys
    # are available to it.
    query_positions = mx.arange(Tq) + (Tkv - Tq)
    key_positions = mx.arange(Tkv)

    future = (
        key_positions[None, :]
        > query_positions[:, None]
    )

    reference_mask = mx.where(
        future,
        -float("inf"),
        0.0,
    ).astype(mx.float32)

    expected = mx.fast.scaled_dot_product_attention(
        q,
        k_repeated,
        v_repeated,
        scale=scale,
        mask=reference_mask,
    )

    # Reference probabilities for inspection/reporting.
    scores = mx.matmul(
        q,
        mx.swapaxes(k_repeated, -1, -2),
    ) * scale

    probabilities = mx.softmax(
        scores + reference_mask,
        axis=-1,
    )

    mx.eval(expected, probabilities)

    expected_shape = (B, Hq, Tq, D)
    shape_ok = (
        getattr(output, "shape", None) == expected_shape
    )

    max_error = None
    finite_ok = False
    reference_ok = False

    if shape_ok:
        mx.eval(output)

        max_error = float(
            mx.max(mx.abs(output - expected)).item()
        )

        finite_ok = bool(
            mx.all(mx.isfinite(output)).item()
        )

        reference_ok = bool(
            mx.allclose(
                output,
                expected,
                rtol=1e-4,
                atol=1e-5,
            ).item()
        )

    checks = {
        "shape_ok": shape_ok,
        "finite_ok": finite_ok,
        "reference_ok": reference_ok,
    }

    print(
        f"Configuration: B={B}, Hq={Hq}, Hkv={Hkv}, "
        f"Tq={Tq}, Tkv={Tkv}, D={D}"
    )
    print(f"Query heads per KV head: {repeats}")
    print(f"Q:             {q.shape}")
    print(f"K:             {k.shape}")
    print(f"V:             {v.shape}")
    print(f"Probabilities: {probabilities.shape}")
    print(f"Output:        {getattr(output, 'shape', None)}")

    if max_error is not None:
        print(f"Max abs error: {max_error:.3e}")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    passed = save_results(
        args=args,
        q=q,
        k=k,
        v=v,
        output=output,
        probabilities=probabilities,
        max_error=max_error,
        checks=checks,
    )

    if not passed:
        raise SystemExit(
            "One or more basic GQA checks failed."
        )

    print("All basic GQA checks passed.")


if __name__ == "__main__":
    main()