from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(csv_path: str | Path) -> list[dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_standard_plots(slot_csv: str | Path, plot_dir: str | Path) -> None:
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    mpl_config_dir = plot_dir / ".mplconfig"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return

    rows = read_rows(slot_csv)
    if not rows:
        return

    _scatter_by_baseline(
        rows,
        x_key="snr_su1_db",
        y_key="vmaf_rx_su1",
        ylabel="Received VMAF SU1",
        xlabel="SU1 SNR (dB)",
        out_path=plot_dir / "vmaf_by_snr.png",
        plt=plt,
    )
    _scatter_by_baseline(
        rows,
        x_key="snr_su1_db",
        y_key="R_su1_delivered_bps",
        ylabel="Delivered bitrate SU1 (bps)",
        xlabel="SU1 SNR (dB)",
        out_path=plot_dir / "bitrate_by_snr.png",
        plt=plt,
    )
    _pareto(rows, plot_dir / "pareto_vmaf_bitrate.png", plt)
    _layer_frequency(rows, plot_dir / "layer_selection_frequency.png", plt)
    _ratio_bar(rows, "sic_success", "SIC success ratio", plot_dir / "sic_success_ratio.png", plt)
    _ratio_bar(rows, "pu_qos_success", "PU QoS success ratio", plot_dir / "pu_qos_success_ratio.png", plt)


def write_summary_plots(summary_csv: str | Path, plot_dir: str | Path) -> None:
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    mpl_config_dir = plot_dir / ".mplconfig"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return

    rows = read_rows(summary_csv)
    if not rows:
        return
    _summary_vmaf_bar(rows, plot_dir / "summary_mean_vmaf.png", plt)
    _summary_bitrate_bar(rows, plot_dir / "summary_throughput_mbps.png", plt)
    _summary_ratio_bar(rows, plot_dir / "summary_outage_sic_ratio.png", plt)
    _summary_objective_bar(rows, plot_dir / "summary_objective.png", plt)


def _scatter_by_baseline(rows, x_key, y_key, xlabel, ylabel, out_path, plt) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["baseline_name"]].append(row)
    plt.figure(figsize=(8, 5))
    for baseline, items in groups.items():
        xs = [float(item[x_key]) for item in items]
        ys = [float(item[y_key]) for item in items]
        plt.scatter(xs, ys, s=12, alpha=0.6, label=baseline)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _pareto(rows, out_path, plt) -> None:
    plt.figure(figsize=(8, 5))
    groups = defaultdict(list)
    for row in rows:
        groups[row["baseline_name"]].append(row)
    for baseline, items in groups.items():
        xs = [float(item["R_su1_delivered_bps"]) + float(item["R_su2_delivered_bps"]) for item in items]
        ys = [(float(item["vmaf_rx_su1"]) + float(item["vmaf_rx_su2"])) / 2.0 for item in items]
        plt.scatter(xs, ys, s=12, alpha=0.6, label=baseline)
    plt.xlabel("Total delivered SU throughput (bps)")
    plt.ylabel("Mean received VMAF")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _layer_frequency(rows, out_path, plt) -> None:
    counter = Counter()
    for row in rows:
        counter[(row["baseline_name"], "su1", row["selected_layer_su1"])] += 1
        counter[(row["baseline_name"], "su2", row["selected_layer_su2"])] += 1
    labels = [f"{base}-{user}-{layer}" for (base, user, layer), _count in counter.items()]
    values = list(counter.values())
    plt.figure(figsize=(max(10, len(labels) * 0.45), 5))
    plt.bar(labels, values)
    plt.ylabel("Selections")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _ratio_bar(rows, key, ylabel, out_path, plt) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["baseline_name"]].append(str(row[key]).lower() == "true")
    labels = list(groups)
    ratios = [sum(values) / len(values) if values else 0.0 for values in groups.values()]
    plt.figure(figsize=(8, 5))
    plt.bar(labels, ratios)
    plt.ylabel(ylabel)
    plt.ylim(0, 1.05)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _summary_vmaf_bar(rows, out_path, plt) -> None:
    labels = [row["baseline_name"] for row in rows]
    su1 = [float(row["mean_vmaf_su1"]) for row in rows]
    su2 = [float(row["mean_vmaf_su2"]) for row in rows]
    x = list(range(len(labels)))
    width = 0.38
    plt.figure(figsize=(10, 5))
    plt.bar([item - width / 2 for item in x], su1, width=width, label="SU1")
    plt.bar([item + width / 2 for item in x], su2, width=width, label="SU2")
    plt.ylabel("Mean received VMAF")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _summary_bitrate_bar(rows, out_path, plt) -> None:
    labels = [row["baseline_name"] for row in rows]
    su1 = [float(row["throughput_su1"]) / 1_000_000 for row in rows]
    su2 = [float(row["throughput_su2"]) / 1_000_000 for row in rows]
    su_total = [float(row.get("throughput_su_total", "0")) / 1_000_000 for row in rows]
    x = list(range(len(labels)))
    width = 0.38
    plt.figure(figsize=(10, 5))
    plt.bar([item - width / 2 for item in x], su1, width=width, label="SU1")
    plt.bar([item + width / 2 for item in x], su2, width=width, label="SU2")
    plt.plot(x, su_total, color="black", marker="o", linewidth=1.5, label="SU total")
    plt.ylabel("Delivered throughput (Mbps)")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _summary_ratio_bar(rows, out_path, plt) -> None:
    labels = [row["baseline_name"] for row in rows]
    pu = [float(row["pu_outage_ratio"]) for row in rows]
    sic = [float(row["sic_fail_ratio"]) for row in rows]
    x = list(range(len(labels)))
    width = 0.38
    plt.figure(figsize=(10, 5))
    plt.bar([item - width / 2 for item in x], pu, width=width, label="PU outage")
    plt.bar([item + width / 2 for item in x], sic, width=width, label="SIC fail")
    plt.ylabel("Ratio")
    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _summary_objective_bar(rows, out_path, plt) -> None:
    labels = [row["baseline_name"] for row in rows]
    values = [float(row["average_objective"]) for row in rows]
    plt.figure(figsize=(10, 5))
    plt.bar(labels, values)
    plt.ylabel("Average objective")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
