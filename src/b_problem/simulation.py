from __future__ import annotations

import math

import numpy as np

from .problem_3 import MultiStagePolicy
from .data import MultiStageSpec, TwoComponentCase
from .problem_2 import TwoComponentPolicy


def _summary(costs: np.ndarray, price: float) -> dict[str, float]:
    mean_cost = float(np.mean(costs))
    sd_cost = float(np.std(costs, ddof=1))
    standard_error = sd_cost / math.sqrt(len(costs))
    return {
        "replications": float(len(costs)),
        "simulated_cost": mean_cost,
        "simulated_profit": price - mean_cost,
        "cost_sd": sd_cost,
        "profit_standard_error": standard_error,
        "profit_ci95_lower": price - mean_cost - 1.96 * standard_error,
        "profit_ci95_upper": price - mean_cost + 1.96 * standard_error,
    }


def simulate_two_component_policy(
    case: TwoComponentCase,
    policy: TwoComponentPolicy,
    replications: int,
    seed: int,
    max_cycles: int = 100_000,
) -> tuple[dict[str, float], np.ndarray]:
    """执行独立事件仿真，仅用于验证问题二的精确马尔可夫模型。"""
    rng = np.random.default_rng(seed)
    costs = np.empty(replications, dtype=float)
    total_cycles = 0

    components = (case.component1, case.component2)
    inspect_new = (policy.inspect_new_1, policy.inspect_new_2)
    inspect_recovered = (policy.inspect_recovered_1, policy.inspect_recovered_2)

    for replication in range(replications):
        # 每个留存零件记录为（真实是否合格，是否已有合格证书）；None 表示缺货。
        inventory: list[tuple[bool, bool] | None] = [None, None]
        cost = 0.0
        cycles = 0
        while True:
            cycles += 1
            total_cycles += 1
            if cycles > max_cycles:
                raise RuntimeError("Simulation entered a non-absorbing policy class.")
            for index, component in enumerate(components):
                item = inventory[index]
                if item is not None and item[1]:
                    continue
                if item is not None and inspect_recovered[index]:
                    cost += component.inspection_cost
                    if item[0]:
                        inventory[index] = (True, True)
                        continue
                    inventory[index] = None

                if inventory[index] is None:
                    if inspect_new[index]:
                        while True:
                            cost += component.purchase_cost + component.inspection_cost
                            if rng.random() >= component.defect_rate:
                                inventory[index] = (True, True)
                                break
                    else:
                        actual_good = rng.random() >= component.defect_rate
                        cost += component.purchase_cost
                        inventory[index] = (actual_good, False)

            cost += case.product.assembly_cost
            product_good = (
                bool(inventory[0][0])
                and bool(inventory[1][0])
                and rng.random() >= case.product.defect_rate
            )
            if policy.inspect_final:
                cost += case.product.inspection_cost
            if product_good:
                break
            if not policy.inspect_final:
                cost += case.product.exchange_loss
            if policy.disassemble:
                cost += case.product.disassembly_cost
            else:
                inventory = [None, None]
        costs[replication] = cost

    summary = _summary(costs, case.product.price)
    summary["mean_cycles"] = total_cycles / replications
    return summary, costs


def simulate_multistage_optimum(
    spec: MultiStageSpec,
    policy: MultiStagePolicy,
    replications: int,
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    """对“子件已有合格证书并允许回用”的问题三策略进行向量化仿真。

    题目实例的最优策略属于这一类：检测所有零件和半成品，拆解失败装配件，
    且无损拆解后继续保留已经取得的确定合格信息。
    """
    if not all(policy.component_inspections):
        raise ValueError("该仿真验证器要求检测全部原始零配件。")
    if not all(policy.semi_inspections) or not all(policy.semi_disassemblies):
        raise ValueError("该仿真验证器要求检测并回用全部半成品。")
    if not policy.final_disassembly:
        raise ValueError("该仿真验证器要求拆解不合格最终成品。")

    rng = np.random.default_rng(seed)
    costs = np.zeros(replications, dtype=float)
    for component in spec.components:
        counts = rng.geometric(1.0 - component.defect_rate, size=replications)
        costs += counts * (component.purchase_cost + component.inspection_cost)
    for semi in spec.semiproducts:
        counts = rng.geometric(1.0 - semi.defect_rate, size=replications)
        costs += counts * (semi.assembly_cost + semi.inspection_cost)
        costs += (counts - 1) * semi.disassembly_cost
    final_counts = rng.geometric(1.0 - spec.final.defect_rate, size=replications)
    costs += final_counts * spec.final.assembly_cost
    costs += (final_counts - 1) * spec.final.disassembly_cost
    if policy.final_inspection:
        costs += final_counts * spec.final.inspection_cost
    else:
        costs += (final_counts - 1) * spec.exchange_loss
    summary = _summary(costs, spec.price)
    summary["mean_final_assemblies"] = float(np.mean(final_counts))
    summary["mean_customer_returns"] = float(np.mean(final_counts - 1))
    return summary, costs
