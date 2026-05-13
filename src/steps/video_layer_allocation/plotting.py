from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def plot_step3_results(
    candidate_csv: str | Path,
    selection_csv: str | Path,
    output_dir: str | Path,
) -> None:
    candidate_rows = _read_rows(Path(candidate_csv))
    selection_rows = _read_rows(Path(selection_csv))
    if not candidate_rows:
        raise ValueError(f"No candidates found in {candidate_csv}")
    if not selection_rows:
        raise ValueError(f"No selections found in {selection_csv}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_total_vmaf_vs_layers(candidate_rows, selection_rows, output_dir / "step3_total_vmaf_vs_layers.png")
    plot_user_vmaf_vs_layers(candidate_rows, selection_rows, output_dir / "step3_user_vmaf_vs_layers.png")


def plot_total_vmaf_vs_layers(
    candidate_rows: list[dict[str, str]],
    selection_rows: list[dict[str, str]],
    output_path: str | Path,
) -> None:
    by_layer_count: dict[int, list[float]] = defaultdict(list)
    feasible_by_layer_count: dict[int, list[float]] = defaultdict(list)
    for row in candidate_rows:
        layer_count = _total_selected_layers(row)
        total_vmaf = float(row["total_vmaf"])
        by_layer_count[layer_count].append(total_vmaf)
        if _as_bool(row["rate_feasible"]) and _as_bool(row["qoe_feasible"]):
            feasible_by_layer_count[layer_count].append(total_vmaf)

    selected_layer_count = sum(int(row["selected_layer_id"]) + 1 for row in selection_rows if int(row["selected_layer_id"]) >= 0)
    selected_total_vmaf = sum(float(row["selected_vmaf"]) for row in selection_rows)
    max_layer_count = max(10, max(by_layer_count), selected_layer_count)
    all_points = [(key, max(values)) for key, values in sorted(by_layer_count.items())]
    feasible_by_x = {
        key: max(values)
        for key, values in feasible_by_layer_count.items()
    }
    feasible_x = list(range(0, max_layer_count + 1))
    feasible_y = [feasible_by_x.get(x, math.nan) for x in feasible_x]

    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if all_points:
        ax.plot(
            [item[0] for item in all_points],
            [item[1] for item in all_points],
            color="#8a8a8a",
            marker="o",
            markersize=5,
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
            label="Candidate tốt nhất theo số lớp",
            zorder=2,
        )
    if feasible_by_x:
        ax.plot(
            feasible_x,
            feasible_y,
            color="red",
            marker="o",
            markersize=7,
            linewidth=2.6,
            label=f"Candidate khả thi (0-{max_layer_count} lớp)",
            zorder=4,
        )
    ax.scatter(
        [selected_layer_count],
        [selected_total_vmaf],
        color="black",
        marker="x",
        s=120,
        linewidths=2.5,
        label="Nghiệm được chọn",
        zorder=6,
    )
    ax.set_title("VMAF tổng theo số lớp video")
    ax.set_xlabel("Tổng số lớp video được chọn")
    ax.set_ylabel("Tổng VMAF")
    ax.set_xlim(0, max_layer_count)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_user_vmaf_vs_layers(
    candidate_rows: list[dict[str, str]],
    selection_rows: list[dict[str, str]],
    output_path: str | Path,
) -> None:
    user_ids = [row.get("user_id", row.get("su_id", "")) for row in selection_rows]
    vmafs = [float(row["selected_vmaf"]) for row in selection_rows]
    labels = [row["selected_layer_name"] for row in selection_rows]
    roles = [row.get("role", "") for row in selection_rows]
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    colors = ["#4c78a8" if role == "PU" else "#f58518" for role in roles]
    bars = ax.bar(user_ids, vmafs, color=colors, edgecolor="black", linewidth=0.6)
    for bar, vmaf, layer_name in zip(bars, vmafs, labels, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{vmaf:.1f}\n{layer_name}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    threshold = _plot_threshold(selection_rows)
    ax.axhline(threshold, color="black", linestyle="--", linewidth=1.0, label=f"Ngưỡng VMAF = {threshold:g}")
    ax.set_title("VMAF theo từng user sau chọn lớp video")
    ax.set_xlabel("User")
    ax.set_ylabel("VMAF")
    ax.set_ylim(0, max(100.0, max(vmafs) + 15.0))
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _total_selected_layers(row: dict[str, str]) -> int:
    total = 0
    for key, value in row.items():
        if key.endswith("_layer_id"):
            layer_id = int(value)
            if layer_id >= 0:
                total += layer_id + 1
    return total


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def _plot_threshold(selection_rows: list[dict[str, str]]) -> float:
    su_thresholds = []
    all_thresholds = []
    for row in selection_rows:
        selected_vmaf = float(row["selected_vmaf"])
        vmaf_margin = float(row["vmaf_margin"])
        threshold = selected_vmaf - vmaf_margin
        all_thresholds.append(threshold)
        if row.get("role", "").upper() == "SU":
            su_thresholds.append(threshold)
    if su_thresholds:
        return min(su_thresholds)
    if all_thresholds:
        return min(all_thresholds)
    return 60.0
