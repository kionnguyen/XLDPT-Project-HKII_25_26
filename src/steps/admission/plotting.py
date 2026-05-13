from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from src.steps.admission.model import RateFeasibilityPoint, ScenarioResult
from src.utils.config import ensure_dirs


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def pairing_summary_rows(results: list[ScenarioResult]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, float, float], list[ScenarioResult]] = defaultdict(list)
    for result in results:
        grouped[(result.n_su, result.primary_rate, result.secondary_rate)].append(result)

    rows: list[dict[str, object]] = []
    for (n_su, primary_rate, secondary_rate), items in sorted(grouped.items()):
        counts = [item.pair_count for item in items]
        rows.append(
            {
                "n_pu": items[0].n_pu,
                "n_su": n_su,
                "primary_rate": primary_rate,
                "secondary_rate": secondary_rate,
                "trials": len(items),
                "mean_pair_count": sum(counts) / len(counts),
                "min_pair_count": min(counts),
                "max_pair_count": max(counts),
            }
        )
    return rows


def pair_rows(results: list[ScenarioResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        for pair in result.pairs:
            rows.append(
                {
                    "scenario_id": pair.scenario_id,
                    "trial": pair.trial,
                    "n_pu": result.n_pu,
                    "n_su": result.n_su,
                    "primary_rate": pair.primary_rate,
                    "secondary_rate": pair.secondary_rate,
                    "pu_id": pair.pu_id,
                    "su_id": pair.su_id,
                    "pu_sorted_rank": pair.pu_sorted_rank,
                    "su_sorted_rank": pair.su_sorted_rank,
                    "pu_power_norm": pair.pu_power_norm,
                    "su_power_norm": pair.su_power_norm,
                    "su_individual_threshold_norm": pair.su_individual_threshold_norm,
                    "sum_rate_threshold_norm": pair.sum_rate_threshold_norm,
                    "admission_threshold_norm": pair.admission_threshold_norm,
                    "margin_norm": pair.margin_norm,
                    "margin_db": pair.margin_db,
                }
            )
    return rows


def user_power_rows(results: list[ScenarioResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        for kind, users in (("pu", result.pu_powers), ("su", result.su_powers)):
            for user in users:
                rows.append(
                    {
                        "scenario_id": result.scenario_id,
                        "trial": result.trial,
                        "n_pu": result.n_pu,
                        "n_su": result.n_su,
                        "primary_rate": result.primary_rate,
                        "secondary_rate": result.secondary_rate,
                        "user_kind": kind,
                        "user_id": user.user_id,
                        "sorted_rank": user.sorted_rank,
                        "normalized_power": user.normalized_power,
                    }
                )
    return rows


def rate_rows(points: list[RateFeasibilityPoint]) -> list[dict[str, object]]:
    return [
        {
            "case_name": point.case_name,
            "snr_db": point.snr_db,
            "primary_rate_target": point.primary_rate_target,
            "secondary_rate_target": point.secondary_rate_target,
            "pu_power_norm": point.pu_power_norm,
            "su_power_norm": point.su_power_norm,
            "theta_power_norm": point.theta_power_norm,
            "r1_su_common": point.r1_su_common,
            "r2_pu": point.r2_pu,
            "r3_su_private": point.r3_su_private,
            "su_rate": point.su_rate,
            "sum_rate": point.sum_rate,
        }
        for point in points
    ]


def selected_pairing_scenario(
    results: list[ScenarioResult],
    *,
    primary_rate: float,
    secondary_rate: float,
    trial: int = 0,
) -> ScenarioResult:
    for result in results:
        if (
            result.trial == trial
            and result.primary_rate == primary_rate
            and result.secondary_rate == secondary_rate
        ):
            return result
    raise ValueError("No pairing scenario matches the requested R0, Rs, and trial")


def pairing_matrix_rows(
    scenario: ScenarioResult,
    *,
    bandwidth_mhz: float = 1.0,
) -> list[dict[str, object]]:
    selected = {(pair.pu_id, pair.su_id) for pair in scenario.pairs}
    selected_su = {pair.su_id for pair in scenario.pairs}
    best_missed = best_missed_pairs(scenario)
    rows: list[dict[str, object]] = []
    for pu in sorted(scenario.pu_powers, key=lambda item: int(item.user_id[2:])):
        su_threshold, sum_threshold, threshold = (0.0, 0.0, 0.0)
        for su in sorted(scenario.su_powers, key=lambda item: int(item.user_id[2:])):
            su_threshold, sum_threshold, threshold = _threshold_for_matrix_cell(scenario, pu.normalized_power)
            feasible = su.normalized_power > threshold
            sum_rate_mbps = math.log2(1.0 + pu.normalized_power + su.normalized_power) * bandwidth_mhz
            state = "selected" if (pu.user_id, su.user_id) in selected else "available"
            if (pu.user_id, su.user_id) in best_missed:
                state = "best_missed"
            elif su.user_id in selected_su and state != "selected":
                state = "su_already_used"
            elif not feasible:
                state = "infeasible"
            rows.append(
                {
                    "pu_id": pu.user_id,
                    "su_id": su.user_id,
                    "primary_rate": scenario.primary_rate,
                    "secondary_rate": scenario.secondary_rate,
                    "pu_power_norm": pu.normalized_power,
                    "su_power_norm": su.normalized_power,
                    "admission_threshold_norm": threshold,
                    "feasible": feasible,
                    "sum_rate_mbps": sum_rate_mbps,
                    "state": state,
                }
            )
    return rows


def best_missed_pairs(scenario: ScenarioResult) -> set[tuple[str, str]]:
    selected = {(pair.pu_id, pair.su_id) for pair in scenario.pairs}
    selected_su = {pair.su_id for pair in scenario.pairs}
    missed: set[tuple[str, str]] = set()
    for pu in scenario.pu_powers:
        candidates = []
        for su in scenario.su_powers:
            if (pu.user_id, su.user_id) in selected or su.user_id in selected_su:
                continue
            _su_threshold, _sum_threshold, threshold = _threshold_for_matrix_cell(
                scenario,
                pu.normalized_power,
            )
            if su.normalized_power <= threshold:
                continue
            sum_rate = math.log2(1.0 + pu.normalized_power + su.normalized_power)
            candidates.append((sum_rate, su.user_id))
        if candidates:
            _rate, su_id = max(candidates, key=lambda item: item[0])
            missed.add((pu.user_id, su_id))
    return missed


def _threshold_for_matrix_cell(scenario: ScenarioResult, pu_power_norm: float) -> tuple[float, float, float]:
    su_individual = 2.0 ** scenario.secondary_rate - 1.0
    sum_rate_minus_pu = 2.0 ** (scenario.primary_rate + scenario.secondary_rate) - 1.0 - pu_power_norm
    return su_individual, sum_rate_minus_pu, max(su_individual, sum_rate_minus_pu)


def plot_pairing_count(rows: list[dict[str, object]], output_path: str | Path) -> None:
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    grouped: dict[tuple[int, float], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["n_su"]), float(row["primary_rate"]))].append(row)

    for (n_su, primary_rate), items in sorted(grouped.items()):
        items = sorted(items, key=lambda item: float(item["secondary_rate"]))
        ax.plot(
            [float(item["secondary_rate"]) for item in items],
            [float(item["mean_pair_count"]) for item in items],
            marker="o",
            linewidth=1.8,
            label=f"CR-RSMA N(PU,SU)=(10,{n_su}), R0={primary_rate:g}",
        )

    ax.set_xlabel("Rate of secondary, Rs (bit/s/Hz)")
    ax.set_ylabel("Number of couples")
    ax.set_title("Number of PU-SU pairs admitted by CR-RSMA")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ensure_dirs(Path(output_path).parent)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_rate_feasibility(points: list[RateFeasibilityPoint], output_path: str | Path) -> None:
    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    items = sorted(
        [point for point in points if point.case_name == "R0>Rs"],
        key=lambda point: point.snr_db,
    )
    if not items:
        raise ValueError("No R0>Rs rate feasibility points to plot")

    ax.plot([p.snr_db for p in items], [p.sum_rate for p in items], "-o", label="Sum Rate (Proposed)")
    ax.plot([p.snr_db for p in items], [p.r2_pu for p in items], "--s", label="PU Rate (R2)")
    ax.plot([p.snr_db for p in items], [p.su_rate for p in items], "-.^", label="SU Rate (R1+R3)")
    ax.axhline(items[0].primary_rate_target, color="red", linestyle="--", label="R0 (Threshold of PU)")
    ax.axhline(items[0].secondary_rate_target, color="purple", linestyle=":", label="Rs (Threshold of SU)")
    ax.set_title("PU-priority CR-RSMA rate feasibility (R0 > Rs)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Rate (bit/s/Hz)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    ensure_dirs(Path(output_path).parent)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_pairing_matrix(
    scenario: ScenarioResult,
    output_path: str | Path,
    *,
    bandwidth_mhz: float = 1.0,
) -> None:
    rows = pairing_matrix_rows(scenario, bandwidth_mhz=bandwidth_mhz)
    selected = {
        (row["pu_id"], row["su_id"])
        for row in rows
        if row["state"] == "selected"
    }
    best_missed = {
        (row["pu_id"], row["su_id"])
        for row in rows
        if row["state"] == "best_missed"
    }
    value_by_cell = {
        (str(row["pu_id"]), str(row["su_id"])): float(row["sum_rate_mbps"])
        for row in rows
    }
    feasible_by_cell = {
        (str(row["pu_id"]), str(row["su_id"])): bool(row["feasible"])
        for row in rows
    }

    pu_users = sorted(scenario.pu_powers, key=lambda item: item.sorted_rank)
    su_users = sorted(scenario.su_powers, key=lambda item: item.sorted_rank)
    pu_ids = [item.user_id for item in pu_users]
    su_ids = [item.user_id for item in su_users]

    plt = _import_pyplot()
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, len(su_ids))
    ax.set_ylim(0, len(pu_ids))
    ax.invert_yaxis()
    ax.set_xticks([index + 0.5 for index in range(len(su_ids))], su_ids, rotation=0)
    ax.set_yticks([index + 0.5 for index in range(len(pu_ids))], pu_ids)
    ax.set_xlabel("SU theo thứ tự duyệt: Pm giảm dần")
    ax.set_ylabel("PU theo thứ tự duyệt: P0 tăng dần")
    ax.set_title(
        f"Ma trận bắt cặp PU-SU, R0={scenario.primary_rate:g}, Rs={scenario.secondary_rate:g}, "
        f"lần lặp={scenario.trial}"
    )

    for row_index, pu_id in enumerate(pu_ids):
        for col_index, su_id in enumerate(su_ids):
            key = (pu_id, su_id)
            if key in selected:
                facecolor = "#1e96e8"
                text_color = "white"
                font_weight = "bold"
            elif key in best_missed:
                facecolor = "#ffc20a"
                text_color = "black"
                font_weight = "bold"
            elif not feasible_by_cell.get(key, False):
                facecolor = "#f2f2f2"
                text_color = "#777777"
                font_weight = "normal"
            else:
                facecolor = "#ffffff"
                text_color = "#333333"
                font_weight = "normal"
            rect = plt.Rectangle((col_index, row_index), 1, 1, facecolor=facecolor, edgecolor="#d0d0d0")
            ax.add_patch(rect)
            value = value_by_cell.get(key, 0.0)
            ax.text(
                col_index + 0.5,
                row_index + 0.5,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7,
                fontweight=font_weight,
            )

    ax.legend(
        handles=[
            Patch(facecolor="#1e96e8", edgecolor="#d0d0d0", label="Cặp PU-SU được chọn"),
            Patch(facecolor="#ffc20a", edgecolor="#d0d0d0", label="Cặp khả thi tốt nhất bị bỏ lỡ"),
            Patch(facecolor="#ffffff", edgecolor="#d0d0d0", label="Cặp khả thi nhưng không được chọn"),
            Patch(facecolor="#f2f2f2", edgecolor="#d0d0d0", label="Cặp không khả thi"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    fig.tight_layout()
    ensure_dirs(Path(output_path).parent)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
