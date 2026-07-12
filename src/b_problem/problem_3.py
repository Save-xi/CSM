from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Iterable

import numpy as np
import pandas as pd

from .data import AssemblySpec, ComponentSpec, MultiStageSpec


COST_KEYS = (
    "component_purchase",
    "component_inspection",
    "semi_assembly",
    "semi_inspection",
    "semi_disassembly",
    "final_assembly",
    "final_inspection",
    "final_disassembly",
    "exchange_loss",
)

EVENT_KEYS = (
    "component_purchases",
    "component_inspections",
    "semi_assemblies",
    "semi_inspections",
    "semi_disassemblies",
    "final_assemblies",
    "final_inspections",
    "final_disassemblies",
    "customer_returns",
)


def _zero_dict(keys: Iterable[str]) -> dict[str, float]:
    return {key: 0.0 for key in keys}


def _add_dicts(*items: dict[str, float]) -> dict[str, float]:
    keys = set().union(*(item.keys() for item in items))
    return {key: sum(item.get(key, 0.0) for item in items) for key in keys}


def _scale_dict(item: dict[str, float], factor: float) -> dict[str, float]:
    return {key: value * factor for key, value in item.items()}


@dataclass(frozen=True, order=True)
class MultiStagePolicy:
    component_inspections: tuple[int, ...]
    semi_inspections: tuple[int, ...]
    semi_disassemblies: tuple[int, ...]
    final_inspection: int
    final_disassembly: int

    def __post_init__(self) -> None:
        if len(self.component_inspections) != 8:
            raise ValueError("题目给定实例要求包含 8 个零配件检测变量。")
        if len(self.semi_inspections) != 3 or len(self.semi_disassemblies) != 3:
            raise ValueError("题目给定实例要求半成品检测与拆解决策各包含 3 个变量。")
        if any(bit not in (0, 1) for bit in self.bits):
            raise ValueError("所有决策变量都必须为 0 或 1。")

    @property
    def bits(self) -> tuple[int, ...]:
        return (
            *self.component_inspections,
            *self.semi_inspections,
            *self.semi_disassemblies,
            self.final_inspection,
            self.final_disassembly,
        )

    @property
    def code(self) -> str:
        return (
            "".join(map(str, self.component_inspections))
            + "|"
            + "".join(map(str, self.semi_inspections))
            + "|"
            + "".join(map(str, self.semi_disassemblies))
            + "|"
            + str(self.final_inspection)
            + "|"
            + str(self.final_disassembly)
        )

    @property
    def compact_code(self) -> str:
        return "".join(map(str, self.bits))

    @property
    def active_decisions(self) -> int:
        return sum(self.bits)

    @classmethod
    def from_iterable(cls, bits: Iterable[int]) -> "MultiStagePolicy":
        values = tuple(int(value) for value in bits)
        if len(values) != 16:
            raise ValueError("多工序生产决策方案必须包含 16 个二进制变量。")
        return cls(values[:8], values[8:11], values[11:14], values[14], values[15])


@dataclass
class NodeResult:
    good_probability: float
    expected_cost: float
    guaranteed_good: bool
    proper: bool
    cost_breakdown: dict[str, float] = field(default_factory=lambda: _zero_dict(COST_KEYS))
    events: dict[str, float] = field(default_factory=lambda: _zero_dict(EVENT_KEYS))
    decisions: dict[str, int] = field(default_factory=dict)


@dataclass
class MultiStageEvaluation:
    policy: MultiStagePolicy
    proper: bool
    expected_cost: float
    expected_profit: float
    initial_release_good_probability: float
    cost_breakdown: dict[str, float]
    events: dict[str, float]

    def as_record(self) -> dict[str, float | str | bool]:
        record: dict[str, float | str | bool] = {
            "policy": self.policy.code,
            "proper": self.proper,
            "expected_cost": self.expected_cost,
            "expected_profit": self.expected_profit,
            "initial_release_good_probability": self.initial_release_good_probability,
        }
        record.update({f"cost_{key}": value for key, value in self.cost_breakdown.items()})
        record.update(self.events)
        return record


def _leaf_result(component: ComponentSpec, inspect: int) -> NodeResult:
    costs = _zero_dict(COST_KEYS)
    events = _zero_dict(EVENT_KEYS)
    if inspect:
        count = 1.0 / (1.0 - component.defect_rate)
        costs["component_purchase"] = count * component.purchase_cost
        costs["component_inspection"] = count * component.inspection_cost
        events["component_purchases"] = count
        events["component_inspections"] = count
        return NodeResult(1.0, sum(costs.values()), True, True, costs, events)
    costs["component_purchase"] = component.purchase_cost
    events["component_purchases"] = 1.0
    return NodeResult(
        1.0 - component.defect_rate,
        component.purchase_cost,
        False,
        True,
        costs,
        events,
    )


def _semi_result(
    node: AssemblySpec,
    children: list[NodeResult],
    inspect: int,
    disassemble: int,
) -> NodeResult:
    if not all(child.proper for child in children):
        return NodeResult(0.0, math.inf, False, False)
    child_cost = sum(child.expected_cost for child in children)
    child_quality = math.prod(child.good_probability for child in children)
    attempt_quality = (1.0 - node.defect_rate) * child_quality
    child_costs = _add_dicts(*(child.cost_breakdown for child in children))
    child_events = _add_dicts(*(child.events for child in children))

    if not inspect:
        costs = child_costs.copy()
        events = child_events.copy()
        costs["semi_assembly"] += node.assembly_cost
        events["semi_assemblies"] += 1.0
        return NodeResult(
            attempt_quality,
            child_cost + node.assembly_cost,
            False,
            True,
            costs,
            events,
        )

    if not disassemble:
        attempts = 1.0 / attempt_quality
        costs = _scale_dict(child_costs, attempts)
        events = _scale_dict(child_events, attempts)
        costs["semi_assembly"] += attempts * node.assembly_cost
        costs["semi_inspection"] += attempts * node.inspection_cost
        events["semi_assemblies"] += attempts
        events["semi_inspections"] += attempts
        return NodeResult(1.0, sum(costs.values()), True, True, costs, events)

    if not all(child.guaranteed_good for child in children):
        # 若未被检出的不合格子部件持续回收使用，过程将陷入无限循环。
        return NodeResult(0.0, math.inf, False, False)
    attempts = 1.0 / (1.0 - node.defect_rate)
    failures = node.defect_rate / (1.0 - node.defect_rate)
    costs = child_costs.copy()
    events = child_events.copy()
    costs["semi_assembly"] += attempts * node.assembly_cost
    costs["semi_inspection"] += attempts * node.inspection_cost
    costs["semi_disassembly"] += failures * node.disassembly_cost
    events["semi_assemblies"] += attempts
    events["semi_inspections"] += attempts
    events["semi_disassemblies"] += failures
    return NodeResult(1.0, sum(costs.values()), True, True, costs, events)


def _final_result(
    spec: MultiStageSpec,
    children: list[NodeResult],
    inspect: int,
    disassemble: int,
) -> NodeResult:
    node = spec.final
    if not all(child.proper for child in children):
        return NodeResult(0.0, math.inf, False, False)
    child_costs = _add_dicts(*(child.cost_breakdown for child in children))
    child_events = _add_dicts(*(child.events for child in children))
    child_quality = math.prod(child.good_probability for child in children)
    attempt_quality = (1.0 - node.defect_rate) * child_quality

    if disassemble:
        if not all(child.guaranteed_good for child in children):
            return NodeResult(0.0, math.inf, False, False)
        attempts = 1.0 / (1.0 - node.defect_rate)
        failures = node.defect_rate / (1.0 - node.defect_rate)
        costs = child_costs.copy()
        events = child_events.copy()
        costs["final_assembly"] += attempts * node.assembly_cost
        events["final_assemblies"] += attempts
        costs["final_disassembly"] += failures * node.disassembly_cost
        events["final_disassemblies"] += failures
        if inspect:
            costs["final_inspection"] += attempts * node.inspection_cost
            events["final_inspections"] += attempts
        else:
            costs["exchange_loss"] += failures * spec.exchange_loss
            events["customer_returns"] += failures
        return NodeResult(1.0, sum(costs.values()), True, True, costs, events)

    # 不拆解时，每个不合格成品都将被整体报废并重新生产。
    attempts = 1.0 / attempt_quality
    failures = (1.0 - attempt_quality) / attempt_quality
    costs = _scale_dict(child_costs, attempts)
    events = _scale_dict(child_events, attempts)
    costs["final_assembly"] += attempts * node.assembly_cost
    events["final_assemblies"] += attempts
    if inspect:
        costs["final_inspection"] += attempts * node.inspection_cost
        events["final_inspections"] += attempts
    else:
        costs["exchange_loss"] += failures * spec.exchange_loss
        events["customer_returns"] += failures
    return NodeResult(1.0, sum(costs.values()), True, True, costs, events)


def evaluate_multistage_policy(
    spec: MultiStageSpec, policy: MultiStagePolicy
) -> MultiStageEvaluation:
    components = {
        component.name: _leaf_result(component, policy.component_inspections[index])
        for index, component in enumerate(spec.components)
    }
    semis: dict[str, NodeResult] = {}
    initial_quality = 1.0
    for index, semi in enumerate(spec.semiproducts):
        children = [components[name] for name in semi.children]
        result = _semi_result(
            semi,
            children,
            policy.semi_inspections[index],
            policy.semi_disassemblies[index],
        )
        semis[semi.name] = result
        initial_quality *= result.good_probability
    final_children = [semis[name] for name in spec.final.children]
    final = _final_result(
        spec,
        final_children,
        policy.final_inspection,
        policy.final_disassembly,
    )
    initial_release_quality = (1.0 - spec.final.defect_rate) * initial_quality
    return MultiStageEvaluation(
        policy=policy,
        proper=final.proper,
        expected_cost=final.expected_cost,
        expected_profit=spec.price - final.expected_cost if final.proper else -math.inf,
        initial_release_good_probability=initial_release_quality,
        cost_breakdown=final.cost_breakdown,
        events=final.events,
    )


def all_policy_matrix() -> np.ndarray:
    values = np.arange(2**16, dtype=np.uint32)[:, None]
    shifts = np.arange(15, -1, -1, dtype=np.uint32)[None, :]
    return ((values >> shifts) & 1).astype(np.int8)


def vectorized_policy_costs(
    spec: MultiStageSpec,
    policies: np.ndarray | None = None,
    component_rates: np.ndarray | None = None,
    semi_rates: np.ndarray | None = None,
    final_rate: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """批量计算多个决策方案的期望成本及其有效性。"""
    bits = all_policy_matrix() if policies is None else np.asarray(policies, dtype=np.int8)
    component_rates = (
        np.array([item.defect_rate for item in spec.components], dtype=float)
        if component_rates is None
        else np.asarray(component_rates, dtype=float)
    )
    semi_rates = (
        np.array([item.defect_rate for item in spec.semiproducts], dtype=float)
        if semi_rates is None
        else np.asarray(semi_rates, dtype=float)
    )
    pf = spec.final.defect_rate if final_rate is None else float(final_rate)

    x = bits[:, :8].astype(bool)
    leaf_cost = np.empty((len(bits), 8), dtype=float)
    leaf_quality = np.empty((len(bits), 8), dtype=float)
    leaf_known = x.copy()
    for index, component in enumerate(spec.components):
        leaf_cost[:, index] = np.where(
            x[:, index],
            (component.purchase_cost + component.inspection_cost)
            / (1.0 - component_rates[index]),
            component.purchase_cost,
        )
        leaf_quality[:, index] = np.where(x[:, index], 1.0, 1.0 - component_rates[index])

    name_to_index = {component.name: index for index, component in enumerate(spec.components)}
    semi_cost = np.empty((len(bits), 3), dtype=float)
    semi_quality = np.empty((len(bits), 3), dtype=float)
    semi_known = np.empty((len(bits), 3), dtype=bool)
    proper = np.ones(len(bits), dtype=bool)
    for index, node in enumerate(spec.semiproducts):
        child_indices = [name_to_index[name] for name in node.children]
        child_cost = leaf_cost[:, child_indices].sum(axis=1)
        child_quality = leaf_quality[:, child_indices].prod(axis=1)
        children_known = leaf_known[:, child_indices].all(axis=1)
        q = (1.0 - semi_rates[index]) * child_quality
        y = bits[:, 8 + index].astype(bool)
        z = bits[:, 11 + index].astype(bool)
        no_test_cost = child_cost + node.assembly_cost
        scrap_cost = (no_test_cost + node.inspection_cost) / q
        reuse_cost = child_cost + (
            node.assembly_cost
            + node.inspection_cost
            + semi_rates[index] * node.disassembly_cost
        ) / (1.0 - semi_rates[index])
        invalid_reuse = y & z & ~children_known
        proper &= ~invalid_reuse
        semi_cost[:, index] = np.where(
            ~y,
            no_test_cost,
            np.where(z, reuse_cost, scrap_cost),
        )
        semi_quality[:, index] = np.where(y, 1.0, q)
        semi_known[:, index] = y

    child_cost = semi_cost.sum(axis=1)
    child_quality = semi_quality.prod(axis=1)
    children_known = semi_known.all(axis=1)
    qf = (1.0 - pf) * child_quality
    yf = bits[:, 14].astype(bool)
    zf = bits[:, 15].astype(bool)
    test_scrap_cost = (child_cost + spec.final.assembly_cost + spec.final.inspection_cost) / qf
    market_scrap_cost = (
        child_cost + spec.final.assembly_cost + spec.exchange_loss * (1.0 - qf)
    ) / qf
    reuse_cost = child_cost + (
        spec.final.assembly_cost
        + yf.astype(float) * spec.final.inspection_cost
        + pf
        * (
            spec.final.disassembly_cost
            + (~yf).astype(float) * spec.exchange_loss
        )
    ) / (1.0 - pf)
    proper &= ~(zf & ~children_known)
    cost = np.where(zf, reuse_cost, np.where(yf, test_scrap_cost, market_scrap_cost))
    cost = np.where(proper, cost, np.inf)
    return cost, proper


def enumerate_multistage_policies(
    spec: MultiStageSpec,
) -> tuple[pd.DataFrame, MultiStageEvaluation]:
    bits = all_policy_matrix()
    costs, proper = vectorized_policy_costs(spec, bits)
    profits = np.where(proper, spec.price - costs, -np.inf)
    codes = [MultiStagePolicy.from_iterable(row).code for row in bits]
    frame = pd.DataFrame(
        {
            "policy": codes,
            "proper": proper,
            "expected_cost": costs,
            "expected_profit": profits,
            "active_decisions": bits.sum(axis=1),
        }
    ).sort_values(
        ["proper", "expected_profit", "active_decisions", "policy"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    frame = frame.reset_index(drop=True)
    best_bits = bits[int(np.nanargmin(costs))]
    best = evaluate_multistage_policy(spec, MultiStagePolicy.from_iterable(best_bits))
    return frame, best


def _candidate_dominates(first: NodeResult, second: NodeResult, tolerance: float = 1e-12) -> bool:
    known_ok = first.guaranteed_good or not second.guaranteed_good
    no_worse = (
        first.expected_cost <= second.expected_cost + tolerance
        and first.good_probability + tolerance >= second.good_probability
        and known_ok
    )
    strictly = (
        first.expected_cost < second.expected_cost - tolerance
        or first.good_probability > second.good_probability + tolerance
        or (first.guaranteed_good and not second.guaranteed_good)
    )
    return no_worse and strictly


def _prune_frontier(candidates: list[NodeResult]) -> list[NodeResult]:
    proper = [candidate for candidate in candidates if candidate.proper]
    deduplicated: list[NodeResult] = []
    for candidate in sorted(
        proper,
        key=lambda item: (
            item.expected_cost,
            -item.good_probability,
            -int(item.guaranteed_good),
            sum(item.decisions.values()),
            tuple(sorted(item.decisions.items())),
        ),
    ):
        duplicate = next(
            (
                item
                for item in deduplicated
                if abs(item.expected_cost - candidate.expected_cost) <= 1e-12
                and abs(item.good_probability - candidate.good_probability) <= 1e-12
                and item.guaranteed_good == candidate.guaranteed_good
            ),
            None,
        )
        if duplicate is None:
            deduplicated.append(candidate)
    return [
        candidate
        for candidate in deduplicated
        if not any(
            _candidate_dominates(other, candidate)
            for other in deduplicated
            if other is not candidate
        )
    ]


def optimize_by_tree_dp(spec: MultiStageSpec) -> tuple[MultiStageEvaluation, dict[str, int]]:
    """在题目给定的装配树上执行基于 Pareto 前沿的动态规划。"""
    leaf_frontiers: dict[str, list[NodeResult]] = {}
    for index, component in enumerate(spec.components):
        frontier: list[NodeResult] = []
        for inspect in (0, 1):
            candidate = _leaf_result(component, inspect)
            candidate.decisions = {f"x{index + 1}": inspect}
            frontier.append(candidate)
        leaf_frontiers[component.name] = frontier

    semi_frontiers: dict[str, list[NodeResult]] = {}
    frontier_sizes: dict[str, int] = {}
    for index, semi in enumerate(spec.semiproducts):
        candidates: list[NodeResult] = []
        child_frontiers = [leaf_frontiers[name] for name in semi.children]
        for children in itertools.product(*child_frontiers):
            for inspect in (0, 1):
                # 未检测时拆解决策 z 不起作用，统一取 0 作为规范表示。
                disassembly_values = (0,) if not inspect else (0, 1)
                for disassemble in disassembly_values:
                    result = _semi_result(semi, list(children), inspect, disassemble)
                    result.decisions = _add_dicts(*(child.decisions for child in children))
                    result.decisions[f"y{index + 1}"] = inspect
                    result.decisions[f"z{index + 1}"] = disassemble
                    candidates.append(result)
        frontier = _prune_frontier(candidates)
        semi_frontiers[semi.name] = frontier
        frontier_sizes[semi.name] = len(frontier)

    finals: list[MultiStageEvaluation] = []
    for children in itertools.product(*(semi_frontiers[name] for name in spec.final.children)):
        for inspect in (0, 1):
            for disassemble in (0, 1):
                result = _final_result(spec, list(children), inspect, disassemble)
                if not result.proper:
                    continue
                decisions: dict[str, int] = {}
                for child in children:
                    decisions.update({key: int(value) for key, value in child.decisions.items()})
                component_bits = tuple(decisions[f"x{i}"] for i in range(1, 9))
                semi_inspections = tuple(decisions[f"y{i}"] for i in range(1, 4))
                semi_disassemblies = tuple(decisions[f"z{i}"] for i in range(1, 4))
                policy = MultiStagePolicy(
                    component_bits,
                    semi_inspections,
                    semi_disassemblies,
                    inspect,
                    disassemble,
                )
                finals.append(
                    MultiStageEvaluation(
                        policy,
                        True,
                        result.expected_cost,
                        spec.price - result.expected_cost,
                        (1.0 - spec.final.defect_rate)
                        * math.prod(child.good_probability for child in children),
                        result.cost_breakdown,
                        result.events,
                    )
                )
    best_profit = max(item.expected_profit for item in finals)
    tied = [item for item in finals if abs(item.expected_profit - best_profit) <= 1e-10]
    best = min(tied, key=lambda item: (item.policy.active_decisions, item.policy.code))
    frontier_sizes["root_candidates"] = len(finals)
    return best, frontier_sizes


def spec_with_rates(
    spec: MultiStageSpec,
    component_rates: np.ndarray,
    semi_rates: np.ndarray,
    final_rate: float,
) -> MultiStageSpec:
    components = tuple(
        ComponentSpec(
            item.name,
            float(component_rates[index]),
            item.purchase_cost,
            item.inspection_cost,
        )
        for index, item in enumerate(spec.components)
    )
    semis = tuple(
        AssemblySpec(
            item.name,
            item.children,
            float(semi_rates[index]),
            item.assembly_cost,
            item.inspection_cost,
            item.disassembly_cost,
        )
        for index, item in enumerate(spec.semiproducts)
    )
    final = AssemblySpec(
        spec.final.name,
        spec.final.children,
        float(final_rate),
        spec.final.assembly_cost,
        spec.final.inspection_cost,
        spec.final.disassembly_cost,
    )
    return MultiStageSpec(components, semis, final, spec.price, spec.exchange_loss)


def main() -> None:
    """单独运行问题三，并交叉核对树形动态规划与完整枚举。"""
    import argparse
    import json
    from pathlib import Path

    from b_problem.data import load_problem_config, multistage_spec

    parser = argparse.ArgumentParser(description="问题三：多工序装配树生产决策")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="B 题项目根目录。",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_problem_config(root / "config" / "problem.yaml")
    spec = multistage_spec(config)

    print("[问题三] 正在执行装配树动态规划……")
    dp_best, frontier_sizes = optimize_by_tree_dp(spec)
    print("[问题三] 正在枚举并核对全部 65536 种方案……")
    frame, enum_best = enumerate_multistage_policies(spec)
    if dp_best.policy != enum_best.policy or not np.isclose(
        dp_best.expected_profit, enum_best.expected_profit
    ):
        raise AssertionError("树形动态规划与完整枚举结果不一致。")

    summary = {
        "policy": enum_best.policy.code,
        "expected_cost": enum_best.expected_cost,
        "expected_profit": enum_best.expected_profit,
        "proper_policy_count": int(frame["proper"].sum()),
        "total_policy_count": len(frame),
        "frontier_sizes": frontier_sizes,
        "cost_breakdown": enum_best.cost_breakdown,
    }
    output = root / "outputs" / "data" / "problem3_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[问题三] 唯一最优策略：{enum_best.policy.code}")
    print(f"[问题三] 单位合格交付期望利润：{enum_best.expected_profit:.4f} 元")
    print(f"[问题三] 结果已写入：{output}")


if __name__ == "__main__":
    main()
