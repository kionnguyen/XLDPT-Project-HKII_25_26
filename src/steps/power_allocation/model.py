from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PairInput:
    pair_id: str
    resource_block: int
    pu_id: str
    su_id: str
    primary_rate: float
    secondary_rate: float
    pu_power_norm: float
    su_power_norm_max: float
    admission_threshold_norm: float
    admission_margin_db: float


@dataclass(frozen=True)
class RsmaRate:
    theta_norm: float
    inter_pair_interference_norm: float
    effective_noise_norm: float
    gamma_su_common: float
    gamma_pu_private: float
    gamma_su_private: float
    su_common_mbps: float
    pu_private_mbps: float
    su_private_mbps: float
    pu_total_mbps: float
    su_total_mbps: float
    pair_total_mbps: float
    sum_capacity_mbps: float


@dataclass(frozen=True)
class ConstraintMargins:
    power_margin: float
    pu_rate_margin_mbps: float
    su_rate_margin_mbps: float
    alpha_fair_margin: float
    delay_margin_mbps: float
    reliability_margin: float
    theta_lower_margin: float
    theta_upper_margin: float
    su_common_power_margin: float

    @property
    def feasible(self) -> bool:
        return (
            self.power_margin >= -1e-9
            and self.pu_rate_margin_mbps >= -1e-9
            and self.su_rate_margin_mbps >= -1e-9
            and self.alpha_fair_margin >= -1e-9
            and self.delay_margin_mbps >= -1e-9
            and self.reliability_margin >= -1e-9
            and self.theta_lower_margin >= -1e-9
            and self.theta_upper_margin >= -1e-9
            and self.su_common_power_margin >= -1e-9
        )


@dataclass(frozen=True)
class PairPowerSolution:
    pair: PairInput
    alpha: float
    su_power_norm: float
    rates: RsmaRate
    margins: ConstraintMargins


@dataclass(frozen=True)
class LagrangeMultipliers:
    power: float
    pu_rate: tuple[float, ...]
    su_rate: tuple[float, ...]
    alpha_fair: tuple[float, ...]
    delay: tuple[float, ...]
    reliability: tuple[float, ...]
    theta_lower: tuple[float, ...]
    theta_upper: tuple[float, ...]
    su_common_power: tuple[float, ...]


@dataclass(frozen=True)
class DynamicPenalties:
    power: float
    pu_rate: tuple[float, ...]
    su_rate: tuple[float, ...]
    alpha_fair: tuple[float, ...]
    delay: tuple[float, ...]
    reliability: tuple[float, ...]
    theta_lower: tuple[float, ...]
    theta_upper: tuple[float, ...]
    su_common_power: tuple[float, ...]


@dataclass(frozen=True)
class IterationLog:
    iteration: int
    objective: float
    lagrangian_value: float
    alpha_values: tuple[float, ...]
    power_margin: float
    feasible: bool
    lambda_power: float


@dataclass(frozen=True)
class PowerAllocationConfig:
    bandwidth_mhz: float = 1.0
    noise_density_dbm_hz: float = -174.0
    fixed_channel_abs: float = 1.0
    w_pu: float = 2.0
    w_su: float = 1.0
    power_budget_fraction: float = 2.0
    alpha_min: float = 0.05
    alpha_min_fair: float = 0.5
    alpha_max: float = 1.0
    alpha_step: float = 0.01
    su_common_min_fraction: float = 0.05
    base_layer_rate_mbps: float = 1.0
    gamma_min: float = 0.0
    inter_pair_interference_factor: float = 0.0
    iterations: int = 80
    inner_iterations: int = 40
    step_size: float = 0.5
    primal_step_size: float = 0.08
    step_decay_power: float = 0.5
    primal_step_decay_power: float = 0.5
    min_step_size: float = 1e-4
    min_primal_step_size: float = 1e-4
    dynamic_penalty_initial: float = 1.0
    dynamic_penalty_growth: float = 1.08
    dynamic_penalty_decay: float = 0.995
    dynamic_penalty_max: float = 50.0
    convergence_tol: float = 1e-5


@dataclass(frozen=True)
class PowerAllocationResult:
    pair_solutions: tuple[PairPowerSolution, ...]
    objective_value: float
    feasible: bool
    iterations: tuple[IterationLog, ...]
    multipliers: LagrangeMultipliers


def noise_power_w(config: PowerAllocationConfig) -> float:
    bandwidth_hz = config.bandwidth_mhz * 1_000_000.0
    noise_dbm = config.noise_density_dbm_hz + 10.0 * math.log10(bandwidth_hz)
    return 10.0 ** ((noise_dbm - 30.0) / 10.0)


def normalized_to_tx_power_w(
    normalized_power: float, config: PowerAllocationConfig
) -> float:
    if config.fixed_channel_abs <= 0.0:
        raise ValueError("fixed_channel_abs must be positive")
    channel_gain = config.fixed_channel_abs**2
    return normalized_power * noise_power_w(config) / channel_gain


def rsma_pair_rates(
    *,
    pu_power_norm: float,
    su_power_norm: float,
    primary_rate: float,
    secondary_rate: float,
    bandwidth_mhz: float,
    su_common_min_fraction: float = 0.0,
    inter_pair_interference_norm: float = 0.0,
) -> RsmaRate:
    if pu_power_norm <= 0.0:
        raise ValueError("pu_power_norm must be positive")
    if su_power_norm < 0.0:
        raise ValueError("su_power_norm must be non-negative")
    if primary_rate <= 0.0 or secondary_rate <= 0.0:
        raise ValueError("primary_rate and secondary_rate must be positive")
    if not 0.0 <= su_common_min_fraction < 1.0:
        raise ValueError("su_common_min_fraction must be in [0, 1)")
    if inter_pair_interference_norm < 0.0:
        raise ValueError("inter_pair_interference_norm must be non-negative")

    effective_noise_norm = 1.0 + inter_pair_interference_norm
    effective_pu_power = pu_power_norm / effective_noise_norm
    effective_su_power = su_power_norm / effective_noise_norm
    sum_capacity = math.log2(1.0 + effective_pu_power + effective_su_power)
    y = sum_capacity / (1.0 + secondary_rate / primary_rate)
    theta_effective = effective_pu_power / (2.0**y - 1.0) - 1.0
    max_theta_effective = (1.0 - su_common_min_fraction) * effective_su_power
    theta_effective = min(max(theta_effective, 0.0), max_theta_effective)
    theta = theta_effective * effective_noise_norm

    gamma1 = max(su_power_norm - theta, 0.0) / (
        theta + pu_power_norm + effective_noise_norm
    )
    gamma2 = pu_power_norm / (theta + effective_noise_norm)
    gamma3 = theta / effective_noise_norm
    r1 = bandwidth_mhz * math.log2(1.0 + gamma1)
    r2 = bandwidth_mhz * math.log2(1.0 + gamma2)
    r3 = bandwidth_mhz * math.log2(1.0 + gamma3)
    return RsmaRate(
        theta_norm=theta,
        inter_pair_interference_norm=inter_pair_interference_norm,
        effective_noise_norm=effective_noise_norm,
        gamma_su_common=gamma1,
        gamma_pu_private=gamma2,
        gamma_su_private=gamma3,
        su_common_mbps=r1,
        pu_private_mbps=r2,
        su_private_mbps=r3,
        pu_total_mbps=r2,
        su_total_mbps=r1 + r3,
        pair_total_mbps=r1 + r2 + r3,
        sum_capacity_mbps=bandwidth_mhz * sum_capacity,
    )


def lagrangian_power_allocation(
    pairs: list[PairInput],
    config: PowerAllocationConfig,
) -> PowerAllocationResult:
    if not pairs:
        raise ValueError("Step 2 requires at least one selected PU-SU pair")
    if config.alpha_min_fair < config.alpha_min:
        raise ValueError("alpha_min_fair must be greater than or equal to alpha_min")
    if config.power_budget_fraction < len(pairs) * config.alpha_min_fair:
        raise ValueError(
            "power_budget_fraction is too small for the alpha_min_fair constraint"
        )

    multipliers = _zero_multipliers(len(pairs))
    penalties = _initial_penalties(len(pairs), config)
    alpha_values = _initial_alpha_values(len(pairs), config)
    a_values = tuple(math.log(alpha) for alpha in alpha_values)
    logs: list[IterationLog] = []
    best_feasible: tuple[float, tuple[float, ...], list[PairPowerSolution]] | None = (
        None
    )
    best_any: tuple[float, tuple[float, ...], list[PairPowerSolution]] | None = None
    previous_objective: float | None = None

    for iteration in range(config.iterations):
        a_values, alpha_values, solutions, objective, lagrangian_value = (
            _solve_inner_dual_subproblem(
                pairs,
                a_values,
                config,
                multipliers,
                penalties,
                iteration,
            )
        )
        feasible = all(solution.margins.feasible for solution in solutions)
        power_margin = config.power_budget_fraction - sum(alpha_values)
        if feasible and (best_feasible is None or objective > best_feasible[0]):
            best_feasible = (objective, alpha_values, solutions)
        if best_any is None or objective > best_any[0]:
            best_any = (objective, alpha_values, solutions)

        logs.append(
            IterationLog(
                iteration=iteration,
                objective=objective,
                lagrangian_value=lagrangian_value,
                alpha_values=alpha_values,
                power_margin=power_margin,
                feasible=feasible,
                lambda_power=multipliers.power,
            )
        )
        penalties = _update_dynamic_penalties(penalties, solutions, config)
        multipliers = _update_multipliers(multipliers, solutions, iteration, config)
        if (
            feasible
            and previous_objective is not None
            and abs(objective - previous_objective) < config.convergence_tol
        ):
            break
        previous_objective = objective

    selected = best_feasible or best_any
    if selected is None:
        raise RuntimeError("Power allocation failed to evaluate candidates")
    objective, _alpha_values, solutions = selected
    selected_lagrangian_value = _lagrangian_value(
        solutions, objective, multipliers, penalties
    )
    if not logs or tuple(round(s.alpha, 12) for s in solutions) != tuple(
        round(alpha, 12) for alpha in logs[-1].alpha_values
    ):
        logs.append(
            IterationLog(
                iteration=len(logs),
                objective=objective,
                lagrangian_value=selected_lagrangian_value,
                alpha_values=tuple(solution.alpha for solution in solutions),
                power_margin=config.power_budget_fraction
                - sum(solution.alpha for solution in solutions),
                feasible=all(solution.margins.feasible for solution in solutions),
                lambda_power=multipliers.power,
            )
        )
    return PowerAllocationResult(
        pair_solutions=tuple(solutions),
        objective_value=objective,
        feasible=all(solution.margins.feasible for solution in solutions),
        iterations=tuple(logs),
        multipliers=multipliers,
    )


def _initial_alpha_values(
    num_pairs: int, config: PowerAllocationConfig
) -> tuple[float, ...]:
    if (
        config.alpha_min <= 0.0
        or config.alpha_min_fair <= 0.0
        or config.alpha_max <= 0.0
    ):
        raise ValueError("alpha_min, alpha_min_fair, and alpha_max must be positive")
    base = [config.alpha_min_fair for _ in range(num_pairs)]
    spare = max(0.0, config.power_budget_fraction - sum(base))
    for index in range(num_pairs):
        if spare <= 0.0:
            break
        room = config.alpha_max - base[index]
        added = min(room, spare / (num_pairs - index))
        base[index] += added
        spare -= added
    return tuple(base)


def _zero_multipliers(num_pairs: int) -> LagrangeMultipliers:
    zeros = tuple(0.0 for _ in range(num_pairs))
    return LagrangeMultipliers(
        power=0.0,
        pu_rate=zeros,
        su_rate=zeros,
        alpha_fair=zeros,
        delay=zeros,
        reliability=zeros,
        theta_lower=zeros,
        theta_upper=zeros,
        su_common_power=zeros,
    )


def _initial_penalties(
    num_pairs: int, config: PowerAllocationConfig
) -> DynamicPenalties:
    values = tuple(config.dynamic_penalty_initial for _ in range(num_pairs))
    return DynamicPenalties(
        power=config.dynamic_penalty_initial,
        pu_rate=values,
        su_rate=values,
        alpha_fair=values,
        delay=values,
        reliability=values,
        theta_lower=values,
        theta_upper=values,
        su_common_power=values,
    )


def _solve_inner_dual_subproblem(
    pairs: list[PairInput],
    a_values: tuple[float, ...],
    config: PowerAllocationConfig,
    multipliers: LagrangeMultipliers,
    penalties: DynamicPenalties,
    outer_iteration: int,
) -> tuple[tuple[float, ...], tuple[float, ...], list[PairPowerSolution], float, float]:
    current_a = a_values
    for _inner in range(config.inner_iterations):
        primal_step = _diminishing_step(
            config.primal_step_size,
            config.primal_step_decay_power,
            config.min_primal_step_size,
            outer_iteration,
        )
        gradient = _finite_difference_gradient(
            pairs, current_a, config, multipliers, penalties
        )
        next_a = tuple(
            a + primal_step * grad for a, grad in zip(current_a, gradient, strict=True)
        )
        next_alpha = _project_alpha_values(tuple(math.exp(a) for a in next_a), config)
        current_a = tuple(math.log(alpha) for alpha in next_alpha)

    alpha_values = _project_alpha_values(tuple(math.exp(a) for a in current_a), config)
    current_a = tuple(math.log(alpha) for alpha in alpha_values)
    solutions = _solutions_for_alpha_values(pairs, alpha_values, config)
    objective = _objective(solutions, config)
    lagrangian_value = _lagrangian_value(solutions, objective, multipliers, penalties)
    return current_a, alpha_values, solutions, objective, lagrangian_value


def _finite_difference_gradient(
    pairs: list[PairInput],
    a_values: tuple[float, ...],
    config: PowerAllocationConfig,
    multipliers: LagrangeMultipliers,
    penalties: DynamicPenalties,
) -> tuple[float, ...]:
    eps = 1e-5
    gradient: list[float] = []
    for index in range(len(a_values)):
        plus = list(a_values)
        minus = list(a_values)
        plus[index] += eps
        minus[index] -= eps
        plus_value = _lagrangian_value_for_a_values(
            pairs, tuple(plus), config, multipliers, penalties
        )
        minus_value = _lagrangian_value_for_a_values(
            pairs, tuple(minus), config, multipliers, penalties
        )
        gradient.append((plus_value - minus_value) / (2.0 * eps))
    return tuple(gradient)


def _lagrangian_value_for_a_values(
    pairs: list[PairInput],
    a_values: tuple[float, ...],
    config: PowerAllocationConfig,
    multipliers: LagrangeMultipliers,
    penalties: DynamicPenalties,
) -> float:
    alpha_values = _project_alpha_values(tuple(math.exp(a) for a in a_values), config)
    solutions = _solutions_for_alpha_values(pairs, alpha_values, config)
    return _lagrangian_value(
        solutions, _objective(solutions, config), multipliers, penalties
    )


def _solutions_for_alpha_values(
    pairs: list[PairInput],
    alpha_values: tuple[float, ...],
    config: PowerAllocationConfig,
) -> list[PairPowerSolution]:
    power_margin = config.power_budget_fraction - sum(alpha_values)
    su_power_values = tuple(
        alpha * pair.su_power_norm_max
        for pair, alpha in zip(pairs, alpha_values, strict=True)
    )
    return [
        _solution_for_pair(
            pair,
            alpha,
            config,
            power_margin,
            inter_pair_interference_norm=_inter_pair_interference_norm(
                pairs,
                su_power_values,
                current_index=index,
                factor=config.inter_pair_interference_factor,
            ),
        )
        for index, (pair, alpha) in enumerate(zip(pairs, alpha_values, strict=True))
    ]


def _inter_pair_interference_norm(
    pairs: list[PairInput],
    su_power_values: tuple[float, ...],
    *,
    current_index: int,
    factor: float,
) -> float:
    if factor < 0.0:
        raise ValueError("inter_pair_interference_factor must be non-negative")
    if factor == 0.0:
        return 0.0
    other_pair_power = sum(
        pair.pu_power_norm + su_power
        for index, (pair, su_power) in enumerate(
            zip(pairs, su_power_values, strict=True)
        )
        if index != current_index
    )
    return factor * other_pair_power


def _project_alpha_values(
    alpha_values: tuple[float, ...], config: PowerAllocationConfig
) -> tuple[float, ...]:
    lower = config.alpha_min_fair
    upper = config.alpha_max
    clipped = tuple(min(max(alpha, lower), upper) for alpha in alpha_values)
    if sum(clipped) <= config.power_budget_fraction + 1e-12:
        return clipped

    low = min(clipped) - upper
    high = max(clipped) - lower
    for _ in range(80):
        tau = (low + high) / 2.0
        projected = tuple(min(max(alpha - tau, lower), upper) for alpha in clipped)
        if sum(projected) > config.power_budget_fraction:
            low = tau
        else:
            high = tau
    tau = high
    return tuple(min(max(alpha - tau, lower), upper) for alpha in clipped)


def _solution_for_pair(
    pair: PairInput,
    alpha: float,
    config: PowerAllocationConfig,
    power_margin: float,
    inter_pair_interference_norm: float = 0.0,
) -> PairPowerSolution:
    su_power_norm = alpha * pair.su_power_norm_max
    rates = rsma_pair_rates(
        pu_power_norm=pair.pu_power_norm,
        su_power_norm=su_power_norm,
        primary_rate=pair.primary_rate,
        secondary_rate=pair.secondary_rate,
        bandwidth_mhz=config.bandwidth_mhz,
        su_common_min_fraction=config.su_common_min_fraction,
        inter_pair_interference_norm=inter_pair_interference_norm,
    )
    reliability_margin = min(
        rates.gamma_su_common - config.gamma_min,
        rates.gamma_pu_private - config.gamma_min,
        rates.gamma_su_private - config.gamma_min,
    )
    margins = ConstraintMargins(
        power_margin=power_margin,
        pu_rate_margin_mbps=rates.pu_total_mbps
        - pair.primary_rate * config.bandwidth_mhz,
        su_rate_margin_mbps=rates.su_total_mbps
        - pair.secondary_rate * config.bandwidth_mhz,
        alpha_fair_margin=alpha - config.alpha_min_fair,
        delay_margin_mbps=rates.su_total_mbps - config.base_layer_rate_mbps,
        reliability_margin=reliability_margin,
        theta_lower_margin=rates.theta_norm,
        theta_upper_margin=su_power_norm - rates.theta_norm,
        su_common_power_margin=su_power_norm
        - rates.theta_norm
        - config.su_common_min_fraction * su_power_norm,
    )
    return PairPowerSolution(
        pair=pair,
        alpha=alpha,
        su_power_norm=su_power_norm,
        rates=rates,
        margins=margins,
    )


def _objective(
    solutions: list[PairPowerSolution], config: PowerAllocationConfig
) -> float:
    return sum(
        config.w_pu * solution.rates.pu_total_mbps
        + config.w_su * solution.rates.su_total_mbps
        for solution in solutions
    )


def _lagrangian_value(
    solutions: list[PairPowerSolution],
    objective: float,
    multipliers: LagrangeMultipliers,
    penalties: DynamicPenalties,
) -> float:
    value = objective + multipliers.power * solutions[0].margins.power_margin
    value -= penalties.power * _constraint_violation_penalty(
        solutions[0].margins.power_margin
    )
    for index, solution in enumerate(solutions):
        margins = solution.margins
        value += multipliers.pu_rate[index] * margins.pu_rate_margin_mbps
        value += multipliers.su_rate[index] * margins.su_rate_margin_mbps
        value += multipliers.alpha_fair[index] * margins.alpha_fair_margin
        value += multipliers.delay[index] * margins.delay_margin_mbps
        value += multipliers.reliability[index] * margins.reliability_margin
        value += multipliers.theta_lower[index] * margins.theta_lower_margin
        value += multipliers.theta_upper[index] * margins.theta_upper_margin
        value += multipliers.su_common_power[index] * margins.su_common_power_margin
        value -= penalties.pu_rate[index] * _constraint_violation_penalty(
            margins.pu_rate_margin_mbps
        )
        value -= penalties.su_rate[index] * _constraint_violation_penalty(
            margins.su_rate_margin_mbps
        )
        value -= penalties.alpha_fair[index] * _constraint_violation_penalty(
            margins.alpha_fair_margin
        )
        value -= penalties.delay[index] * _constraint_violation_penalty(
            margins.delay_margin_mbps
        )
        value -= penalties.reliability[index] * _constraint_violation_penalty(
            margins.reliability_margin
        )
        value -= penalties.theta_lower[index] * _constraint_violation_penalty(
            margins.theta_lower_margin
        )
        value -= penalties.theta_upper[index] * _constraint_violation_penalty(
            margins.theta_upper_margin
        )
        value -= penalties.su_common_power[index] * _constraint_violation_penalty(
            margins.su_common_power_margin
        )
    return value


def _constraint_violation_penalty(margin: float) -> float:
    violation = max(0.0, -margin)
    return violation + violation**2


def _update_multipliers(
    multipliers: LagrangeMultipliers,
    solutions: list[PairPowerSolution],
    iteration: int,
    config: PowerAllocationConfig,
) -> LagrangeMultipliers:
    step = _diminishing_step(
        config.step_size, config.step_decay_power, config.min_step_size, iteration
    )
    power = max(0.0, multipliers.power - step * solutions[0].margins.power_margin)
    return LagrangeMultipliers(
        power=power,
        pu_rate=_update_tuple(
            multipliers.pu_rate,
            [s.margins.pu_rate_margin_mbps for s in solutions],
            step,
        ),
        su_rate=_update_tuple(
            multipliers.su_rate,
            [s.margins.su_rate_margin_mbps for s in solutions],
            step,
        ),
        alpha_fair=_update_tuple(
            multipliers.alpha_fair,
            [s.margins.alpha_fair_margin for s in solutions],
            step,
        ),
        delay=_update_tuple(
            multipliers.delay, [s.margins.delay_margin_mbps for s in solutions], step
        ),
        reliability=_update_tuple(
            multipliers.reliability,
            [s.margins.reliability_margin for s in solutions],
            step,
        ),
        theta_lower=_update_tuple(
            multipliers.theta_lower,
            [s.margins.theta_lower_margin for s in solutions],
            step,
        ),
        theta_upper=_update_tuple(
            multipliers.theta_upper,
            [s.margins.theta_upper_margin for s in solutions],
            step,
        ),
        su_common_power=_update_tuple(
            multipliers.su_common_power,
            [s.margins.su_common_power_margin for s in solutions],
            step,
        ),
    )


def _update_tuple(
    values: tuple[float, ...], margins: list[float], step: float
) -> tuple[float, ...]:
    return tuple(
        max(0.0, value - step * margin)
        for value, margin in zip(values, margins, strict=True)
    )


def _diminishing_step(
    initial: float, decay_power: float, minimum: float, iteration: int
) -> float:
    if initial <= 0.0 or minimum <= 0.0:
        raise ValueError("step sizes must be positive")
    return max(minimum, initial / ((iteration + 1.0) ** decay_power))


def _update_dynamic_penalties(
    penalties: DynamicPenalties,
    solutions: list[PairPowerSolution],
    config: PowerAllocationConfig,
) -> DynamicPenalties:
    return DynamicPenalties(
        power=_update_penalty(
            penalties.power, solutions[0].margins.power_margin, config
        ),
        pu_rate=_update_penalty_tuple(
            penalties.pu_rate,
            [s.margins.pu_rate_margin_mbps for s in solutions],
            config,
        ),
        su_rate=_update_penalty_tuple(
            penalties.su_rate,
            [s.margins.su_rate_margin_mbps for s in solutions],
            config,
        ),
        alpha_fair=_update_penalty_tuple(
            penalties.alpha_fair,
            [s.margins.alpha_fair_margin for s in solutions],
            config,
        ),
        delay=_update_penalty_tuple(
            penalties.delay, [s.margins.delay_margin_mbps for s in solutions], config
        ),
        reliability=_update_penalty_tuple(
            penalties.reliability,
            [s.margins.reliability_margin for s in solutions],
            config,
        ),
        theta_lower=_update_penalty_tuple(
            penalties.theta_lower,
            [s.margins.theta_lower_margin for s in solutions],
            config,
        ),
        theta_upper=_update_penalty_tuple(
            penalties.theta_upper,
            [s.margins.theta_upper_margin for s in solutions],
            config,
        ),
        su_common_power=_update_penalty_tuple(
            penalties.su_common_power,
            [s.margins.su_common_power_margin for s in solutions],
            config,
        ),
    )


def _update_penalty_tuple(
    values: tuple[float, ...],
    margins: list[float],
    config: PowerAllocationConfig,
) -> tuple[float, ...]:
    return tuple(
        _update_penalty(value, margin, config)
        for value, margin in zip(values, margins, strict=True)
    )


def _update_penalty(
    value: float, margin: float, config: PowerAllocationConfig
) -> float:
    if margin < -1e-9:
        return min(config.dynamic_penalty_max, value * config.dynamic_penalty_growth)
    return max(config.dynamic_penalty_initial, value * config.dynamic_penalty_decay)
