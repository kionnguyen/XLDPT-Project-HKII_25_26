from __future__ import annotations

import csv
from pathlib import Path


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def plot_lagrangian_convergence(iteration_csv: str | Path, output_path: str | Path) -> None:
    rows = _read_iteration_rows(Path(iteration_csv))
    if not rows:
        raise ValueError(f"No iteration rows found in {iteration_csv}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    iterations = [int(row["iteration"]) for row in rows]
    objective = [float(row["objective"]) for row in rows]
    alpha_series = _parse_alpha_series(rows)

    plt = _import_pyplot()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(
        iterations,
        objective,
        color="#1f77b4",
        linewidth=2.0,
        label="Hàm mục tiêu",
    )
    axes[0].set_ylabel("Giá trị")
    axes[0].set_title("Hội tụ hàm mục tiêu ở Step 2")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for idx, values in enumerate(alpha_series):
        axes[1].plot(
            iterations,
            values,
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=f"Hệ số công suất cấp {idx + 1}",
        )
    axes[1].set_xlabel("Vòng lặp")
    axes[1].set_ylabel("Hệ số công suất")
    axes[1].set_ylim(bottom=0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pair_throughput(pair_csv: str | Path, output_path: str | Path) -> None:
    rows = _read_iteration_rows(Path(pair_csv))
    if not rows:
        raise ValueError(f"No pair solution rows found in {pair_csv}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [row["pair_id"] for row in rows]
    pu_rates = [float(row["PU_total_mbps"]) for row in rows]
    su_rates = [float(row["SU_total_mbps"]) for row in rows]
    x_positions = list(range(len(labels)))
    width = 0.38

    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.bar([x - width / 2 for x in x_positions], pu_rates, width, label="PU throughput R2")
    ax.bar([x + width / 2 for x in x_positions], su_rates, width, label="SU throughput R1+R3")
    ax.set_xticks(x_positions, labels, rotation=20, ha="right")
    ax.set_ylabel("Throughput (Mbps)")
    ax.set_title("Step 2B throughput after power allocation")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _read_iteration_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _parse_alpha_series(rows: list[dict[str, str]]) -> list[list[float]]:
    parsed = [
        [float(value) for value in row["alpha_values"].split(";") if value]
        for row in rows
    ]
    if not parsed:
        return []

    pair_count = max(len(values) for values in parsed)
    series: list[list[float]] = [[] for _ in range(pair_count)]
    for values in parsed:
        for idx in range(pair_count):
            series[idx].append(values[idx] if idx < len(values) else float("nan"))
    return series
