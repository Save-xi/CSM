from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
from typing import Iterable

import numpy as np
import pandas as pd

from .data import ComponentSpec, ProductSpec, TwoComponentCase


# N：无零件；KG：已确认合格；UG/UB：真实质量分别为合格/不合格，
# 但企业尚未观测。将 KG 单独编码可以避免对已知合格件重复检测。
STATUS = ("N", "KG", "UG", "UB")
STATES = tuple(itertools.product(STATUS, repeat=2))
STATE_INDEX = {state: index for index, state in enumerate(STATES)}

METRICS = (
    "purchase_1",
    "purchase_2",
    "new_inspection_1",
    "new_inspection_2",
    "recovered_inspection_1",
    "recovered_inspection_2",
    "assembly",
    "final_inspection",
    "detected_failure",
    "disassembly",
    "customer_return",
    "shipment",
    "scrap_product",
)
METRIC_INDEX = {name: index for index, name in enumerate(METRICS)}


@dataclass(frozen=True, order=True)
class TwoComponentPolicy:
    inspect_new_1: int
    inspect_new_2: int
    inspect_final: int
    disassemble: int
    inspect_recovered_1: int
    inspect_recovered_2: int

    def __post_init__(self) -> None:
        if any(bit not in (0, 1) for bit in self.bits):
            raise ValueError("决策方案中的所有变量都必须为 0 或 1。")

    @property
    def bits(self) -> tuple[int, ...]:
        return (
            self.inspect_new_1,
            self.inspect_new_2,
            self.inspect_final,
            self.disassemble,
            self.inspect_recovered_1,
            self.inspect_recovered_2,
        )

    @property
    def code(self) -> str:
        return "".join(map(str, self.bits))

    @property
    def active_decisions(self) -> int:
        return sum(self.bits)

    @classmethod
    def from_iterable(cls, bits: Iterable[int]) -> "TwoComponentPolicy":
        values = tuple(int(value) for value in bits)
        if len(values) != 6:
            raise ValueError("两零件生产决策方案必须包含 6 个二进制变量。")
        return cls(*values)


@dataclass
class MarkovEvaluation:
    case: int
    policy: TwoComponentPolicy
    proper: bool
    expected_cost: float
    expected_profit: float
    spectral_radius: float
    reachable_states: int
    metrics: dict[str, float]
    cost_breakdown: dict[str, float]
    transition_matrix: np.ndarray
    absorption_probabilities: np.ndarray

    def as_record(self) -> dict[str, float | int | str | bool]:
        record: dict[str, float | int | str | bool] = {
            "case": self.case,
            "policy": self.policy.code,
            "proper": self.proper,
            "expected_cost": self.expected_cost,
            "expected_profit": self.expected_profit,
            "spectral_radius": self.spectral_radius,
            "reachable_states": self.reachable_states,
        }
        record.update(self.metrics)
        record.update({f"cost_{key}": value for key, value in self.cost_breakdown.items()})
        return record


def _empty_metric_vector() -> np.ndarray:
    return np.zeros(len(METRICS), dtype=float)


def _acquire_new(
    component: ComponentSpec,
    inspect: int,
    component_number: int,
) -> list[tuple[float, str, np.ndarray]]:
    purchase_key = METRIC_INDEX[f"purchase_{component_number}"]
    inspection_key = METRIC_INDEX[f"new_inspection_{component_number}"]
    if inspect:
        expected_count = 1.0 / (1.0 - component.defect_rate)
        vector = _empty_metric_vector()
        vector[purchase_key] = expected_count
        vector[inspection_key] = expected_count
        return [(1.0, "KG", vector)]
    good = _empty_metric_vector()
    bad = _empty_metric_vector()
    good[purchase_key] = 1.0
    bad[purchase_key] = 1.0
    return [
        (1.0 - component.defect_rate, "UG", good),
        (component.defect_rate, "UB", bad),
    ]


def _prepare_component(
    status: str,
    component: ComponentSpec,
    inspect_new: int,
    inspect_recovered: int,
    component_number: int,
) -> list[tuple[float, str, np.ndarray]]:
    if status == "N":
        return _acquire_new(component, inspect_new, component_number)
    if status == "KG":
        # 无损拆解会保留零件质量及其“已确认合格”状态。
        return [(1.0, "KG", _empty_metric_vector())]
    if not inspect_recovered:
        return [(1.0, status, _empty_metric_vector())]

    recovered_key = METRIC_INDEX[f"recovered_inspection_{component_number}"]
    test_vector = _empty_metric_vector()
    test_vector[recovered_key] = 1.0
    if status == "UG":
        return [(1.0, "KG", test_vector)]

    # 检测出 UB 后将其丢弃，并按新零件策略补购替换件。
    outcomes: list[tuple[float, str, np.ndarray]] = []
    for probability, new_status, vector in _acquire_new(
        component, inspect_new, component_number
    ):
        outcomes.append((probability, new_status, test_vector + vector))
    return outcomes


def _is_good(status: str) -> bool:
    return status in ("KG", "UG")


def _reachable_indices(matrix: np.ndarray, start: int) -> list[int]:
    seen = {start}
    queue: deque[int] = deque([start])
    while queue:
        row = queue.popleft()
        for column in np.flatnonzero(matrix[row] > 1e-14):
            column = int(column)
            if column not in seen:
                seen.add(column)
                queue.append(column)
    return sorted(seen)


def _cost_breakdown(
    metrics: dict[str, float],
    component1: ComponentSpec,
    component2: ComponentSpec,
    product: ProductSpec,
) -> dict[str, float]:
    return {
        "purchase": metrics["purchase_1"] * component1.purchase_cost
        + metrics["purchase_2"] * component2.purchase_cost,
        "new_component_inspection": metrics["new_inspection_1"]
        * component1.inspection_cost
        + metrics["new_inspection_2"] * component2.inspection_cost,
        "recovered_component_inspection": metrics["recovered_inspection_1"]
        * component1.inspection_cost
        + metrics["recovered_inspection_2"] * component2.inspection_cost,
        "assembly": metrics["assembly"] * product.assembly_cost,
        "final_inspection": metrics["final_inspection"] * product.inspection_cost,
        "disassembly": metrics["disassembly"] * product.disassembly_cost,
        "exchange_loss": metrics["customer_return"] * product.exchange_loss,
    }


def evaluate_policy(case: TwoComponentCase, policy: TwoComponentPolicy) -> MarkovEvaluation:
    """利用精确的吸收马尔可夫奖励模型评价给定决策方案。"""
    q_matrix = np.zeros((len(STATES), len(STATES)), dtype=float)
    rewards = np.zeros((len(STATES), len(METRICS)), dtype=float)
    absorption = np.zeros(len(STATES), dtype=float)

    for row, state in enumerate(STATES):
        outcomes1 = _prepare_component(
            state[0],
            case.component1,
            policy.inspect_new_1,
            policy.inspect_recovered_1,
            1,
        )
        outcomes2 = _prepare_component(
            state[1],
            case.component2,
            policy.inspect_new_2,
            policy.inspect_recovered_2,
            2,
        )
        for probability1, status1, vector1 in outcomes1:
            for probability2, status2, vector2 in outcomes2:
                probability = probability1 * probability2
                vector = vector1 + vector2
                vector[METRIC_INDEX["assembly"]] += 1.0
                vector[METRIC_INDEX["final_inspection"]] += policy.inspect_final

                success = (
                    1.0 - case.product.defect_rate
                    if _is_good(status1) and _is_good(status2)
                    else 0.0
                )
                failure = 1.0 - success

                # 零件准备与装配相关累计量在每条概率分支上都会发生。
                rewards[row] += probability * vector
                if policy.inspect_final:
                    rewards[row, METRIC_INDEX["detected_failure"]] += probability * failure
                    rewards[row, METRIC_INDEX["shipment"]] += probability * success
                else:
                    rewards[row, METRIC_INDEX["customer_return"]] += probability * failure
                    rewards[row, METRIC_INDEX["shipment"]] += probability

                absorption[row] += probability * success
                if failure <= 0.0:
                    continue
                rewards[row, METRIC_INDEX["disassembly"]] += probability * failure * policy.disassemble
                rewards[row, METRIC_INDEX["scrap_product"]] += probability * failure * (
                    1 - policy.disassemble
                )
                next_state = (status1, status2) if policy.disassemble else ("N", "N")
                q_matrix[row, STATE_INDEX[next_state]] += probability * failure

    if not np.allclose(q_matrix.sum(axis=1) + absorption, 1.0, atol=1e-11):
        raise AssertionError("状态转移概率与吸收概率之和不等于 1。")

    start = STATE_INDEX[("N", "N")]
    reachable = _reachable_indices(q_matrix, start)
    submatrix = q_matrix[np.ix_(reachable, reachable)]
    eigenvalues = np.linalg.eigvals(submatrix)
    spectral_radius = float(np.max(np.abs(eigenvalues))) if len(eigenvalues) else 0.0
    proper = spectral_radius < 1.0 - 1e-10

    if not proper:
        return MarkovEvaluation(
            case=case.case,
            policy=policy,
            proper=False,
            expected_cost=float("inf"),
            expected_profit=float("-inf"),
            spectral_radius=spectral_radius,
            reachable_states=len(reachable),
            metrics={name: float("inf") for name in METRICS},
            cost_breakdown={},
            transition_matrix=q_matrix,
            absorption_probabilities=absorption,
        )

    values = np.linalg.solve(
        np.eye(len(reachable)) - submatrix,
        rewards[reachable],
    )
    start_values = values[reachable.index(start)]
    metric_values = {name: float(start_values[index]) for index, name in enumerate(METRICS)}
    breakdown = _cost_breakdown(
        metric_values, case.component1, case.component2, case.product
    )
    expected_cost = float(sum(breakdown.values()))
    return MarkovEvaluation(
        case=case.case,
        policy=policy,
        proper=True,
        expected_cost=expected_cost,
        expected_profit=case.product.price - expected_cost,
        spectral_radius=spectral_radius,
        reachable_states=len(reachable),
        metrics=metric_values,
        cost_breakdown=breakdown,
        transition_matrix=q_matrix,
        absorption_probabilities=absorption,
    )


def enumerate_policies(case: TwoComponentCase) -> tuple[pd.DataFrame, list[MarkovEvaluation]]:
    evaluations = [
        evaluate_policy(case, TwoComponentPolicy.from_iterable(bits))
        for bits in itertools.product((0, 1), repeat=6)
    ]
    records = pd.DataFrame([evaluation.as_record() for evaluation in evaluations])
    records = records.sort_values(
        ["proper", "expected_profit", "policy"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    return records, evaluations


def canonical_best(evaluations: list[MarkovEvaluation], tolerance: float = 1e-10) -> MarkovEvaluation:
    proper = [evaluation for evaluation in evaluations if evaluation.proper]
    best_profit = max(evaluation.expected_profit for evaluation in proper)
    tied = [
        evaluation
        for evaluation in proper
        if abs(evaluation.expected_profit - best_profit) <= tolerance
    ]
    return min(tied, key=lambda item: (item.policy.active_decisions, item.policy.code))


def case_with_rates(
    case: TwoComponentCase, p1: float, p2: float, product_rate: float
) -> TwoComponentCase:
    return TwoComponentCase(
        case=case.case,
        component1=ComponentSpec(
            case.component1.name,
            p1,
            case.component1.purchase_cost,
            case.component1.inspection_cost,
        ),
        component2=ComponentSpec(
            case.component2.name,
            p2,
            case.component2.purchase_cost,
            case.component2.inspection_cost,
        ),
        product=ProductSpec(
            product_rate,
            case.product.assembly_cost,
            case.product.inspection_cost,
            case.product.price,
            case.product.exchange_loss,
            case.product.disassembly_cost,
        ),
    )


def main() -> None:
    """单独运行问题二，枚举六种情形的全部 64 种方案。"""
    import argparse
    import json
    from pathlib import Path

    from b_problem.data import load_problem_config, two_component_cases

    parser = argparse.ArgumentParser(description="问题二：两零配件闭环生产决策")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="B 题项目根目录。",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_problem_config(root / "config" / "problem.yaml")

    print("[问题二] 正在枚举六种情形的 64 种检测与拆解决策……")
    rows: list[dict[str, float | int | str]] = []
    for case in two_component_cases(config):
        _, evaluations = enumerate_policies(case)
        best = canonical_best(evaluations)
        row = {
            "case": case.case,
            "policy": best.policy.code,
            "expected_cost": best.expected_cost,
            "expected_profit": best.expected_profit,
            "customer_returns": best.metrics["customer_return"],
            "proper_policy_count": sum(item.proper for item in evaluations),
        }
        rows.append(row)
        print(
            f"  情形 {case.case}：最优策略 {best.policy.code}，"
            f"期望利润 {best.expected_profit:.4f} 元"
        )

    output = root / "outputs" / "data" / "problem2_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[问题二] 结果已写入：{output}")


if __name__ == "__main__":
    main()
