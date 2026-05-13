from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class UserPower:
    user_id: str
    normalized_power: float
    sorted_rank: int


@dataclass(frozen=True)
class PairingResult:
    scenario_id: str
    trial: int
    primary_rate: float
    secondary_rate: float
    pu_id: str
    su_id: str
    pu_sorted_rank: int
    su_sorted_rank: int
    pu_power_norm: float
    su_power_norm: float
    su_individual_threshold_norm: float
    sum_rate_threshold_norm: float
    admission_threshold_norm: float
    margin_norm: float
    margin_db: float


@dataclass(frozen=True)
class ScenarioResult:
    scenario_id: str
    trial: int
    n_pu: int
    n_su: int
    primary_rate: float
    secondary_rate: float
    pu_powers: tuple[UserPower, ...]
    su_powers: tuple[UserPower, ...]
    pairs: tuple[PairingResult, ...]

    @property
    def pair_count(self) -> int:
        return len(self.pairs)


@dataclass(frozen=True)
class RateFeasibilityPoint:
    case_name: str
    snr_db: float
    primary_rate_target: float
    secondary_rate_target: float
    pu_power_norm: float
    su_power_norm: float
    theta_power_norm: float
    r1_su_common: float
    r2_pu: float
    r3_su_private: float

    @property
    def su_rate(self) -> float:
        return self.r1_su_common + self.r3_su_private

    @property
    def sum_rate(self) -> float:
        return self.r1_su_common + self.r2_pu + self.r3_su_private


def rsma_admission_threshold_norm(
    pu_power_norm: float,
    primary_rate: float,
    secondary_rate: float,
) -> tuple[float, float, float]:
    """Return normalized CR-RSMA admission thresholds from Algorithm 1.

    The paper uses normalized received powers:

        P0 = P|h0|^2 / sigma2
        Pm = P|hm|^2 / sigma2

    A PU-SU pair is feasible when:

        Pm > max(2^Rs - 1, 2^(R0 + Rs) - 1 - P0)
    """
    if primary_rate < 0.0 or secondary_rate < 0.0:
        raise ValueError("Rates must be non-negative")
    su_individual = 2.0**secondary_rate - 1.0
    sum_rate_minus_pu = 2.0 ** (primary_rate + secondary_rate) - 1.0 - pu_power_norm
    return su_individual, sum_rate_minus_pu, max(su_individual, sum_rate_minus_pu)


def generate_algorithm_powers(
    *,
    n_pu: int,
    n_su: int,
    primary_rate: float,
    secondary_rate: float,
    rng: random.Random,
) -> tuple[list[float], list[float]]:
    """Generate normalized received powers exactly in Algorithm 1 ranges."""
    if n_pu <= 0 or n_su <= 0:
        raise ValueError("n_pu and n_su must be positive")

    upper = 2.0 ** (primary_rate + secondary_rate) - 1.0
    pu_lower = 2.0**primary_rate - 1.0
    su_lower = 2.0**secondary_rate - 1.0
    pu_powers = [pu_lower + (upper - pu_lower) * rng.random() for _ in range(n_pu)]
    su_powers = [su_lower + (upper - su_lower) * rng.random() for _ in range(n_su)]
    return pu_powers, su_powers


def sort_pu_powers(powers: list[float]) -> list[UserPower]:
    return [
        UserPower(user_id=f"PU{index + 1}", normalized_power=value, sorted_rank=rank + 1)
        for rank, (index, value) in enumerate(sorted(enumerate(powers), key=lambda item: item[1]))
    ]


def sort_su_powers(powers: list[float]) -> list[UserPower]:
    return [
        UserPower(user_id=f"SU{index + 1}", normalized_power=value, sorted_rank=rank + 1)
        for rank, (index, value) in enumerate(
            sorted(enumerate(powers), key=lambda item: item[1], reverse=True)
        )
    ]


def run_pairing_trial(
    *,
    n_pu: int,
    n_su: int,
    primary_rate: float,
    secondary_rate: float,
    trial: int,
    rng: random.Random,
) -> ScenarioResult:
    pu_raw, su_raw = generate_algorithm_powers(
        n_pu=n_pu,
        n_su=n_su,
        primary_rate=primary_rate,
        secondary_rate=secondary_rate,
        rng=rng,
    )
    sorted_pu = sort_pu_powers(pu_raw)
    sorted_su = sort_su_powers(su_raw)
    scenario_id = f"Npu{n_pu}_Nsu{n_su}_R0{primary_rate:g}_Rs{secondary_rate:g}_trial{trial}"

    used_su_ids: set[str] = set()
    pairs: list[PairingResult] = []
    for pu in sorted_pu:
        for su in sorted_su:
            if su.user_id in used_su_ids:
                continue
            su_threshold, sum_threshold, threshold = rsma_admission_threshold_norm(
                pu.normalized_power,
                primary_rate,
                secondary_rate,
            )
            if su.normalized_power > threshold:
                used_su_ids.add(su.user_id)
                margin = su.normalized_power - threshold
                margin_db = (
                    10.0 * math.log10(su.normalized_power / threshold)
                    if threshold > 0.0
                    else float("inf")
                )
                pairs.append(
                    PairingResult(
                        scenario_id=scenario_id,
                        trial=trial,
                        primary_rate=primary_rate,
                        secondary_rate=secondary_rate,
                        pu_id=pu.user_id,
                        su_id=su.user_id,
                        pu_sorted_rank=pu.sorted_rank,
                        su_sorted_rank=su.sorted_rank,
                        pu_power_norm=pu.normalized_power,
                        su_power_norm=su.normalized_power,
                        su_individual_threshold_norm=su_threshold,
                        sum_rate_threshold_norm=sum_threshold,
                        admission_threshold_norm=threshold,
                        margin_norm=margin,
                        margin_db=margin_db,
                    )
                )
                break

    return ScenarioResult(
        scenario_id=scenario_id,
        trial=trial,
        n_pu=n_pu,
        n_su=n_su,
        primary_rate=primary_rate,
        secondary_rate=secondary_rate,
        pu_powers=tuple(sorted_pu),
        su_powers=tuple(sorted_su),
        pairs=tuple(pairs),
    )


def run_pairing_sweep(
    *,
    n_pu: int,
    n_su_values: list[int],
    primary_rates: list[float],
    secondary_rates: list[float],
    trials: int,
    seed: int,
) -> list[ScenarioResult]:
    if trials <= 0:
        raise ValueError("trials must be positive")

    results: list[ScenarioResult] = []
    rng = random.Random(seed)
    for n_su in n_su_values:
        for primary_rate in primary_rates:
            for secondary_rate in secondary_rates:
                for trial in range(trials):
                    results.append(
                        run_pairing_trial(
                            n_pu=n_pu,
                            n_su=n_su,
                            primary_rate=primary_rate,
                            secondary_rate=secondary_rate,
                            trial=trial,
                            rng=rng,
                        )
                    )
    return results


def rsma_rate_feasibility_point(
    *,
    case_name: str,
    snr_db: float,
    primary_rate_target: float,
    secondary_rate_target: float,
    pu_power_fraction: float,
    su_power_fraction: float,
) -> RateFeasibilityPoint:
    snr_linear = 10.0 ** (snr_db / 10.0)
    pu_power = snr_linear * pu_power_fraction
    su_power = snr_linear * su_power_fraction
    sum_capacity = math.log2(1.0 + pu_power + su_power)
    y = sum_capacity / (1.0 + secondary_rate_target / primary_rate_target)
    theta_power = pu_power / (2.0**y - 1.0) - 1.0
    theta_power = min(max(theta_power, 0.0), su_power)

    r1 = math.log2(1.0 + max(su_power - theta_power, 0.0) / (theta_power + pu_power + 1.0))
    r2 = math.log2(1.0 + pu_power / (theta_power + 1.0))
    r3 = math.log2(1.0 + theta_power)
    return RateFeasibilityPoint(
        case_name=case_name,
        snr_db=snr_db,
        primary_rate_target=primary_rate_target,
        secondary_rate_target=secondary_rate_target,
        pu_power_norm=pu_power,
        su_power_norm=su_power,
        theta_power_norm=theta_power,
        r1_su_common=r1,
        r2_pu=r2,
        r3_su_private=r3,
    )


def run_rate_feasibility_demo(
    *,
    snr_db_values: list[float],
) -> list[RateFeasibilityPoint]:
    points: list[RateFeasibilityPoint] = []
    cases = [
        {
            "case_name": "R0>Rs",
            "primary_rate_target": 1.5,
            "secondary_rate_target": 1.0,
            "pu_power_fraction": 1.2,
            "su_power_fraction": 0.8,
        },
    ]
    for case in cases:
        for snr_db in snr_db_values:
            points.append(rsma_rate_feasibility_point(snr_db=snr_db, **case))
    return points
