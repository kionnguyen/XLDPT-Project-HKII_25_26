from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path
from typing import Iterable

from src.steps.power_allocation.run_power_allocation import run as run_step2
from src.steps.video_layer_allocation.run_video_layer_allocation import run as run_step3
from src.utils.config import ensure_dirs, load_yaml


DEFAULT_BANDWIDTHS_MHZ = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)


def run_bandwidth_sweep(
    *,
    step2_config: dict,
    step3_config: dict,
    admission_csv: Path,
    output_dir: Path,
    bandwidths_mhz: Iterable[float] = DEFAULT_BANDWIDTHS_MHZ,
) -> None:
    summary_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []

    for bandwidth_mhz in bandwidths_mhz:
        label = _bandwidth_label(bandwidth_mhz)
        case_dir = output_dir / f"B_{label}_MHz"
        step2_dir = case_dir / "step2_power_allocation"
        step3_dir = case_dir / "step3_video_layer_allocation"

        step2_cfg = deepcopy(step2_config)
        step2_cfg.setdefault("power_allocation", {})["bandwidth_mhz"] = float(bandwidth_mhz)
        step3_cfg = deepcopy(step3_config)
        step3_cfg.setdefault("video_layer_allocation", {})["require_phy_feasible"] = False

        step2_result = run_step2(step2_cfg, admission_csv, step2_dir)
        step2_csv = step2_dir / "csv" / "step2_power_allocation_pairs.csv"
        step3_result = run_step3(step3_cfg, step2_csv, step3_dir)

        feasible_candidates = sum(
            1
            for candidate in step3_result.candidates
            if candidate.rate_feasible and candidate.qoe_feasible
        )
        rate_feasible_candidates = sum(
            1 for candidate in step3_result.candidates if candidate.rate_feasible
        )
        total_video_bitrate = sum(
            selection.selected_svc_bitrate_mbps
            for selection in step3_result.user_selections
        )
        total_available_rate = sum(
            selection.available_rate_mbps
            for selection in step3_result.user_selections
        )
        selected_layer_sum = sum(
            selection.selected_layer_id + 1
            for selection in step3_result.user_selections
            if selection.selected_layer_id >= 0
        )
        summary_rows.append(
            {
                "bandwidth_mhz": bandwidth_mhz,
                "step2_objective": step2_result.objective_value,
                "step2_feasible": step2_result.feasible,
                "step3_objective": step3_result.objective_value,
                "total_vmaf": step3_result.total_vmaf,
                "min_vmaf": step3_result.min_vmaf,
                "qoe_feasible": step3_result.qoe_feasible,
                "rate_feasible": step3_result.rate_feasible,
                "feasible_candidate_count": feasible_candidates,
                "rate_feasible_candidate_count": rate_feasible_candidates,
                "candidate_count": len(step3_result.candidates),
                "selected_layer_sum": selected_layer_sum,
                "selected_video_bitrate_mbps": total_video_bitrate,
                "available_rate_sum_mbps": total_available_rate,
                "step2_dir": str(step2_dir),
                "step3_dir": str(step3_dir),
            }
        )

        for selection in step3_result.user_selections:
            selection_rows.append(
                {
                    "bandwidth_mhz": bandwidth_mhz,
                    "pair_id": selection.pair_id,
                    "role": selection.role,
                    "user_id": selection.su_id,
                    "R_available_mbps": selection.available_rate_mbps,
                    "selected_layer_id": selection.selected_layer_id,
                    "selected_layer_name": selection.selected_layer_name,
                    "selected_svc_bitrate_mbps": selection.selected_svc_bitrate_mbps,
                    "selected_vmaf": selection.selected_vmaf,
                    "vmaf_margin": selection.vmaf_margin,
                    "rate_margin_mbps": selection.rate_margin_mbps,
                    "layer_feasible": selection.layer_feasible,
                    "qoe_feasible": selection.qoe_feasible,
                }
            )

    csv_dir = output_dir / "csv"
    plot_dir = output_dir / "plots"
    ensure_dirs(csv_dir, plot_dir)
    summary_csv = csv_dir / "bandwidth_sweep_summary.csv"
    selections_csv = csv_dir / "bandwidth_sweep_user_selections.csv"
    _write_csv(summary_csv, summary_rows)
    _write_csv(selections_csv, selection_rows)
    plot_bandwidth_sweep(summary_csv, selections_csv, plot_dir)


def plot_bandwidth_sweep(
    summary_csv: Path,
    selections_csv: Path,
    output_dir: Path,
) -> None:
    summary_rows = _read_rows(summary_csv)
    selection_rows = _read_rows(selections_csv)
    if not summary_rows:
        raise ValueError(f"No bandwidth sweep summary rows found in {summary_csv}")
    if not selection_rows:
        raise ValueError(f"No bandwidth sweep selection rows found in {selections_csv}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_total_vmaf(summary_rows, output_dir / "bandwidth_vs_total_vmaf.png")
    _plot_feasible_candidates(summary_rows, output_dir / "bandwidth_vs_feasible_candidates.png")
    _plot_selected_video_bitrate(summary_rows, output_dir / "bandwidth_vs_selected_video_bitrate.png")
    _plot_selected_layers(selection_rows, output_dir / "bandwidth_vs_selected_layers.png")
    _plot_user_vmaf(selection_rows, output_dir / "bandwidth_vs_user_vmaf.png")


def _plot_total_vmaf(rows: list[dict[str, str]], output_path: Path) -> None:
    plt = _import_pyplot()
    x = _float_column(rows, "bandwidth_mhz")
    y = _float_column(rows, "total_vmaf")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(x, y, marker="o", linewidth=2.2, color="#2f80ed")
    ax.set_title("Total VMAF versus total bandwidth")
    ax.set_xlabel("Total bandwidth B (MHz)")
    ax.set_ylabel("Total VMAF")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_feasible_candidates(rows: list[dict[str, str]], output_path: Path) -> None:
    plt = _import_pyplot()
    x = _float_column(rows, "bandwidth_mhz")
    feasible = _float_column(rows, "feasible_candidate_count")
    rate_feasible = _float_column(rows, "rate_feasible_candidate_count")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(x, feasible, marker="o", linewidth=2.2, color="#219653", label="Rate + QoE feasible")
    ax.plot(x, rate_feasible, marker="s", linewidth=2.0, color="#f2994a", label="Rate feasible")
    ax.set_title("Feasible candidates versus total bandwidth")
    ax.set_xlabel("Total bandwidth B (MHz)")
    ax.set_ylabel("Number of candidates")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_selected_video_bitrate(rows: list[dict[str, str]], output_path: Path) -> None:
    plt = _import_pyplot()
    x = _float_column(rows, "bandwidth_mhz")
    selected = _float_column(rows, "selected_video_bitrate_mbps")
    available = _float_column(rows, "available_rate_sum_mbps")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(x, selected, marker="o", linewidth=2.2, color="#9b51e0", label="Selected video bitrate")
    ax.plot(x, available, marker="s", linewidth=2.0, color="#828282", label="Available throughput")
    ax.set_title("Selected video bitrate versus total bandwidth")
    ax.set_xlabel("Total bandwidth B (MHz)")
    ax.set_ylabel("Mbps")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_selected_layers(rows: list[dict[str, str]], output_path: Path) -> None:
    plt = _import_pyplot()
    by_user = _rows_by_user(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for user_id, user_rows in by_user.items():
        x = _float_column(user_rows, "bandwidth_mhz")
        y = [int(row["selected_layer_id"]) for row in user_rows]
        ax.step(x, y, where="post", marker="o", linewidth=2.0, label=user_id)
    ax.set_title("Selected video layer versus total bandwidth")
    ax.set_xlabel("Total bandwidth B (MHz)")
    ax.set_ylabel("Selected layer id")
    ax.set_yticks(sorted({int(row["selected_layer_id"]) for row in rows}))
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_user_vmaf(rows: list[dict[str, str]], output_path: Path) -> None:
    plt = _import_pyplot()
    by_user = _rows_by_user(rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for user_id, user_rows in by_user.items():
        x = _float_column(user_rows, "bandwidth_mhz")
        y = _float_column(user_rows, "selected_vmaf")
        ax.plot(x, y, marker="o", linewidth=2.0, label=user_id)
    ax.set_title("Selected VMAF per user versus total bandwidth")
    ax.set_xlabel("Total bandwidth B (MHz)")
    ax.set_ylabel("VMAF")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _rows_by_user(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    by_user: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_user.setdefault(row["user_id"], []).append(row)
    return {
        user_id: sorted(user_rows, key=lambda row: float(row["bandwidth_mhz"]))
        for user_id, user_rows in sorted(by_user.items())
    }


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dirs(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        if not rows:
            return
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _float_column(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(row[key]) for row in rows]


def _bandwidth_label(value: float) -> str:
    text = f"{value:g}".replace(".", "p")
    return text


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 2 + Step 3 bandwidth sweep.")
    parser.add_argument("--step2-config", default="configs/power_allocation_step2.yaml")
    parser.add_argument("--step3-config", default="configs/video_layer_allocation_step3_measured.yaml")
    parser.add_argument(
        "--admission-csv",
        default="results/admission_cr_rsma_multiuser/csv/step2_candidate_pairs.csv",
    )
    parser.add_argument("--output-dir", default="results/bandwidth_sweep_step3")
    parser.add_argument(
        "--bandwidths-mhz",
        nargs="+",
        type=float,
        default=list(DEFAULT_BANDWIDTHS_MHZ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_bandwidth_sweep(
        step2_config=load_yaml(args.step2_config),
        step3_config=load_yaml(args.step3_config),
        admission_csv=Path(args.admission_csv),
        output_dir=Path(args.output_dir),
        bandwidths_mhz=args.bandwidths_mhz,
    )
    print(f"Saved bandwidth sweep results to {args.output_dir}")


if __name__ == "__main__":
    main()
