import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


KEY_FIELDS = (
    "batch",
    "query_heads",
    "kv_heads",
    "query_tokens",
    "kv_tokens",
    "head_dim",
    "dtype",
    "seed",
)


def configuration_key(row):
    return tuple(str(row[field]) for field in KEY_FIELDS)


def is_passed(value):
    return str(value).lower() == "true"


def write_text_if_changed(path, text):
    if (
        path.is_file()
        and path.read_text(encoding="utf-8") == text
    ):
        return

    path.write_text(text, encoding="utf-8")


def remove_figure(path):
    path.unlink(missing_ok=True)
    path.with_suffix(".sha256").unlink(missing_ok=True)


def render_if_changed(path, payload, draw):
    """Reuse an existing PNG when its data/settings are unchanged."""
    signature = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    signature_path = path.with_suffix(".sha256")

    if (
        path.is_file()
        and signature_path.is_file()
        and signature_path.read_text(
            encoding="utf-8"
        ).strip() == signature
    ):
        print(f"Reusing: {path.name}")
        return

    fig = draw()

    try:
        fig.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    signature_path.write_text(
        signature + "\n",
        encoding="utf-8",
    )

    print(f"Saved: {path.name}")


def update_csv(path, row):
    """One row per configuration; the latest result wins."""
    existing_rows = []

    if path.exists() and path.stat().st_size > 0:
        with path.open(
            newline="", encoding="utf-8"
        ) as handle:
            reader = csv.DictReader(handle)

            if reader.fieldnames != list(row):
                raise ValueError(
                    "Existing runs.csv has a different schema. "
                    "Use a new --results-dir."
                )

            existing_rows = list(reader)

    by_configuration = {}

    for saved_row in existing_rows:
        by_configuration[
            configuration_key(saved_row)
        ] = saved_row

    by_configuration[configuration_key(row)] = row
    rows = list(by_configuration.values())

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(row),
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def markdown_table(rows, columns):
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]

    for row in rows:
        values = []

        for column in columns:
            value = row.get(column, "")

            if value is None or value == "":
                value = "—"
            elif column == "max_abs_error":
                value = f"{float(value):.3e}"
            elif column.endswith("_pct"):
                value = f"{float(value):.2f}"

            values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def write_summary(results_dir, rows):
    configurations = [
        "batch",
        "query_heads",
        "kv_heads",
        "query_tokens",
        "kv_tokens",
        "head_dim",
        "seed",
        "max_abs_error",
        "passed",
    ]

    lines = [
        "# Week 2: Grouped-query attention",
        "",
        "Synthetic FP32 inputs with causal masking.",
        "Repeated configurations retain their latest result.",
        "",
        "## Configurations and correctness",
        "",
        markdown_table(rows, configurations),
        "",
        "## Tensor shapes and storage",
        "",
        "Each numbered entry corresponds to the same row above.",
        "",
    ]

    for index, row in enumerate(rows, start=1):
        lines.extend([
            f"### Configuration {index}",
            "",
            markdown_table(
                [
                    {
                        "tensor": name,
                        "shape": row[f"{name}_shape"],
                        "elements": row[f"{name}_elements"],
                        "bytes": row[f"{name}_bytes"],
                    }
                    for name in ["q", "k", "v", "probabilities", "output"]
                ],
                ["tensor", "shape", "elements", "bytes"],
            ),
            "",
            f"- Query heads per KV head: "
            f"{row['query_heads_per_kv_head']}",
            f"- Combined KV bytes: {row['kv_bytes']}",
            f"- MHA baseline KV bytes: {row['mha_kv_bytes']}",
            f"- Combined QKV bytes: {row['qkv_bytes']}",
            f"- MHA baseline QKV bytes: {row['mha_qkv_bytes']}",
            f"- KV reduction factor: "
            f"{float(row['kv_reduction_factor']):.2f}x",
            f"- KV savings: "
            f"{float(row['kv_savings_pct']):.2f}%",
            f"- Total QKV savings: "
            f"{float(row['qkv_savings_pct']):.2f}%",
            "",
        ])

    lines.extend([
        "## Interpretation",
        "",
        "- Sizes are logical tensor payloads, not GPU allocations.",
        "- Explicitly repeated reference K/V arrays are excluded "
        "from underlying KV storage.",
        "- Probability sizes describe the full logical matrix; "
        "fused attention may avoid materializing it.",
        "- Savings use an MHA baseline with Hkv = Hq.",
        "- No latency, bandwidth, energy, or model-quality "
        "improvement is established here.",
        "",
    ])

    write_text_if_changed(
        results_dir / "summary.md",
        "\n".join(lines),
    )


def update_storage_plot(results_dir, rows, current):
    """Sweep Hkv while holding every other configuration field fixed."""
    fixed_fields = tuple(
        field for field in KEY_FIELDS if field != "kv_heads"
    )

    selected = [
        row
        for row in rows
        if (
            all(
                str(row[field]) == str(current[field])
                for field in fixed_fields
            )
            and is_passed(row["passed"])
        )
    ]

    selected.sort(key=lambda row: int(row["kv_heads"]))

    tag = (
        f"B{current['batch']}_Hq{current['query_heads']}"
        f"_Tq{current['query_tokens']}_Tkv{current['kv_tokens']}"
        f"_D{current['head_dim']}_{current['dtype']}"
        f"_seed{current['seed']}"
    )
    path = results_dir / f"storage_sweep_{tag}.png"

    if not selected:
        remove_figure(path)
        return

    hkv = [int(row["kv_heads"]) for row in selected]
    q_bytes = [int(row["q_bytes"]) for row in selected]
    k_bytes = [int(row["k_bytes"]) for row in selected]
    v_bytes = [int(row["v_bytes"]) for row in selected]
    kv_savings = [
        float(row["kv_savings_pct"]) for row in selected
    ]
    qkv_savings = [
        float(row["qkv_savings_pct"]) for row in selected
    ]

    payload = {
        "plot_version": 1,
        "tag": tag,
        "kv_heads": hkv,
        "q_bytes": q_bytes,
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "kv_savings_pct": kv_savings,
        "qkv_savings_pct": qkv_savings,
        "mha_qkv_bytes": int(current["mha_qkv_bytes"]),
    }

    def draw():
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(12, 5)
        )

        x = list(range(len(hkv)))

        # KiB = 1024 bytes.
        q_kib = [value / 1024 for value in q_bytes]
        k_kib = [value / 1024 for value in k_bytes]
        v_kib = [value / 1024 for value in v_bytes]
        q_plus_k = [
            q_value + k_value
            for q_value, k_value in zip(q_kib, k_kib)
        ]

        left.bar(x, q_kib, label="Q")
        left.bar(x, k_kib, bottom=q_kib, label="K")
        left.bar(x, v_kib, bottom=q_plus_k, label="V")
        left.axhline(
            int(current["mha_qkv_bytes"]) / 1024,
            color="black",
            linestyle="--",
            label="MHA QKV baseline",
        )
        left.set(
            xlabel="Number of KV heads",
            ylabel="Logical payload (KiB)",
            title="Q/K/V storage",
            xticks=x,
            xticklabels=[str(value) for value in hkv],
        )
        left.legend()

        right.plot(x, kv_savings, "o-", label="KV savings")
        right.plot(x, qkv_savings, "s-", label="Total QKV savings")
        right.set(
            xlabel="Number of KV heads",
            ylabel="Savings relative to MHA (%)",
            title="Analytical storage reduction",
            xticks=x,
            xticklabels=[str(value) for value in hkv],
            ylim=(0, 100),
        )
        right.grid(alpha=0.25)
        right.legend()

        fig.suptitle(
            f"B={current['batch']}, Hq={current['query_heads']}, "
            f"Tq={current['query_tokens']}, "
            f"Tkv={current['kv_tokens']}, "
            f"D={current['head_dim']}, FP32"
        )
        fig.tight_layout()
        return fig

    render_if_changed(path, payload, draw)


def update_probability_table(
    results_dir,
    probabilities,
    current,
):
    """Export numerical probabilities for batch 0, query head 0."""
    Tq = int(current["query_tokens"])
    Tkv = int(current["kv_tokens"])

    tag = (
        f"B{current['batch']}_Hq{current['query_heads']}"
        f"_Hkv{current['kv_heads']}_Tq{Tq}_Tkv{Tkv}"
        f"_D{current['head_dim']}_{current['dtype']}"
        f"_seed{current['seed']}_b0_qh0"
    )

    csv_path = results_dir / f"probabilities_{tag}.csv"
    png_path = results_dir / f"probabilities_{tag}.png"

    if not is_passed(current["passed"]):
        csv_path.unlink(missing_ok=True)
        remove_figure(png_path)
        return

    values = probabilities[0, 0].tolist()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["query/key", *range(Tkv)])

    # Absolute query positions under shifted causal masking.
    offset = Tkv - Tq

    for i, probability_row in enumerate(values):
        writer.writerow([offset + i, *probability_row])

    write_text_if_changed(csv_path, buffer.getvalue())

    # Large matrices remain available as CSV.
    if Tq > 32 or Tkv > 32:
        remove_figure(png_path)
        return

    payload = {
        "plot_version": 1,
        "tag": tag,
        "probabilities": values,
        "format": "4 significant digits",
    }

    def draw():
        fig, ax = plt.subplots(
            figsize=(
                max(7.0, 2.0 + 0.65 * Tkv),
                max(3.5, 2.0 + 0.40 * Tq),
            )
        )
        ax.axis("off")

        table = ax.table(
            cellText=[
                [f"{float(value):.4g}" for value in row]
                for row in values
            ],
            rowLabels=[
                f"Query {offset + i}" for i in range(Tq)
            ],
            colLabels=[f"Key {j}" for j in range(Tkv)],
            cellLoc="center",
            rowLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9 if max(Tq, Tkv) <= 16 else 7)
        table.scale(1.0, 1.5)

        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("#cccccc")
            cell.set_linewidth(0.5)
            cell.set_facecolor(
                "#eeeeee" if i == 0 or j == -1 else "white"
            )

        ax.set_title(
            "Reference probabilities after masking and softmax\n"
            "Batch 0, query head 0 → KV head 0",
            pad=20,
        )
        fig.text(
            0.5,
            0.02,
            "Numbers shown to 4 significant digits; "
            "CSV retains unrounded values.",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        return fig

    render_if_changed(png_path, payload, draw)


def save_results(
    args,
    q,
    k,
    v,
    output,
    probabilities,
    max_error,
    checks,
):
    results_dir = Path(
        args.results_dir
    ).expanduser().resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    B, Hq, Tq, D = q.shape
    _, Hkv, Tkv, _ = k.shape

    # This experiment explicitly uses FP32: 4 bytes/element.
    element_bytes = 4

    q_elements = B * Hq * Tq * D
    k_elements = B * Hkv * Tkv * D
    v_elements = k_elements
    probability_elements = B * Hq * Tq * Tkv

    q_bytes = q_elements * element_bytes
    k_bytes = k_elements * element_bytes
    v_bytes = v_elements * element_bytes

    kv_bytes = k_bytes + v_bytes
    qkv_bytes = q_bytes + kv_bytes

    mha_kv_bytes = 2 * B * Hq * Tkv * D * element_bytes
    mha_qkv_bytes = q_bytes + mha_kv_bytes

    output_elements = (
        int(output.size)
        if getattr(output, "shape", None) is not None
        else None
    )

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "batch": B,
        "query_heads": Hq,
        "kv_heads": Hkv,
        "query_tokens": Tq,
        "kv_tokens": Tkv,
        "head_dim": D,
        "dtype": "float32",
        "seed": args.seed,
        "query_heads_per_kv_head": Hq // Hkv,
        "q_shape": str(q.shape),
        "k_shape": str(k.shape),
        "v_shape": str(v.shape),
        "probabilities_shape": str(probabilities.shape),
        "output_shape": str(getattr(output, "shape", None)),
        "q_elements": q_elements,
        "k_elements": k_elements,
        "v_elements": v_elements,
        "probabilities_elements": probability_elements,
        "output_elements": output_elements,
        "q_bytes": q_bytes,
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "probabilities_bytes": probability_elements * element_bytes,
        "output_bytes": (
            output_elements * element_bytes
            if output_elements is not None
            else None
        ),
        "kv_bytes": kv_bytes,
        "qkv_bytes": qkv_bytes,
        "mha_kv_bytes": mha_kv_bytes,
        "mha_qkv_bytes": mha_qkv_bytes,
        "kv_reduction_factor": Hq / Hkv,
        "kv_savings_pct": 100 * (1 - kv_bytes / mha_kv_bytes),
        "qkv_savings_pct": 100 * (1 - qkv_bytes / mha_qkv_bytes),
        "max_abs_error": max_error,
        **checks,
        "passed": all(checks.values()),
    }

    rows = update_csv(results_dir / "runs.csv", row)
    write_summary(results_dir, rows)
    update_storage_plot(results_dir, rows, row)
    update_probability_table(results_dir, probabilities, row)

    print(f"KV savings: {row['kv_savings_pct']:.2f}%")
    print(f"Total QKV savings: {row['qkv_savings_pct']:.2f}%")
    print(f"Results saved to: {results_dir}")

    return row["passed"]