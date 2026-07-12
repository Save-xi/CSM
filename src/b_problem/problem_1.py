from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import betaln, betainc, betaincc
from scipy.stats import binom


Decision = Literal["accept", "continue", "reject"]


@dataclass(frozen=True)
class DualEProcessPlan:
    """围绕标称次品率构造两个任意时点有效的单侧 e-process。

    上、下设计次品率只影响抽样效率，不影响错误概率保证：接收方向在
    ``p >= p0`` 下控制误接收概率，拒收方向在 ``p <= p0`` 下控制误拒收概率。
    """

    p_lower: float
    p0: float
    p_upper: float
    accept_error: float
    reject_error: float

    def log_accept_e(self, n: int, defects: int) -> float:
        return defects * math.log(self.p_lower / self.p0) + (n - defects) * math.log(
            (1.0 - self.p_lower) / (1.0 - self.p0)
        )

    def log_reject_e(self, n: int, defects: int) -> float:
        return defects * math.log(self.p_upper / self.p0) + (n - defects) * math.log(
            (1.0 - self.p_upper) / (1.0 - self.p0)
        )

    def decision(self, n: int, defects: int) -> Decision:
        if self.log_reject_e(n, defects) >= math.log(1.0 / self.reject_error):
            return "reject"
        if self.log_accept_e(n, defects) >= math.log(1.0 / self.accept_error):
            return "accept"
        return "continue"

    def integer_boundaries(self, max_n: int) -> pd.DataFrame:
        rows: list[dict[str, float | int]] = []
        accept_defect = math.log(self.p_lower / self.p0)
        accept_good = math.log((1.0 - self.p_lower) / (1.0 - self.p0))
        reject_defect = math.log(self.p_upper / self.p0)
        reject_good = math.log((1.0 - self.p_upper) / (1.0 - self.p0))
        for n in range(1, max_n + 1):
            accept = math.floor(
                (math.log(1.0 / self.accept_error) - n * accept_good)
                / (accept_defect - accept_good)
                + 1e-12
            )
            reject = math.ceil(
                (math.log(1.0 / self.reject_error) - n * reject_good)
                / (reject_defect - reject_good)
                - 1e-12
            )
            rows.append(
                {
                    "n": n,
                    "accept_max_defects": accept if accept >= 0 else np.nan,
                    "reject_min_defects": reject if reject <= n else np.nan,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class SPRTPlan:
    """用于区分可接受次品率 p0 与不可接受次品率 p1 的 Wald 序贯检验。"""

    p0: float
    p1: float
    alpha: float
    beta: float

    @property
    def upper(self) -> float:
        return math.log((1.0 - self.beta) / self.alpha)

    @property
    def lower(self) -> float:
        return math.log(self.beta / (1.0 - self.alpha))

    @property
    def defect_increment(self) -> float:
        return math.log(self.p1 / self.p0)

    @property
    def good_increment(self) -> float:
        return math.log((1.0 - self.p1) / (1.0 - self.p0))

    def log_likelihood_ratio(self, n: int, defects: int) -> float:
        return defects * self.defect_increment + (n - defects) * self.good_increment

    def decision(self, n: int, defects: int) -> Decision:
        score = self.log_likelihood_ratio(n, defects)
        if score >= self.upper:
            return "reject"
        if score <= self.lower:
            return "accept"
        return "continue"

    def integer_boundaries(self, max_n: int) -> pd.DataFrame:
        """返回精确整数判定边界；不存在的边界以 NaN 表示。"""
        rows: list[dict[str, float | int]] = []
        gap = self.defect_increment - self.good_increment
        for n in range(1, max_n + 1):
            accept = math.floor((self.lower - n * self.good_increment) / gap + 1e-12)
            reject = math.ceil((self.upper - n * self.good_increment) / gap - 1e-12)
            rows.append(
                {
                    "n": n,
                    "accept_max_defects": accept if accept >= 0 else np.nan,
                    "reject_min_defects": reject if reject <= n else np.nan,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class FixedBinomialPlan:
    n: int
    acceptance_number: int
    p_good: float
    p_bad: float
    producer_risk: float
    consumer_risk: float

    def acceptance_probability(self, p: float) -> float:
        return float(binom.cdf(self.acceptance_number, self.n, p))


def find_minimum_fixed_plan(
    p_good: float,
    p_bad: float,
    alpha: float,
    beta: float,
    max_n: int = 10_000,
) -> FixedBinomialPlan:
    """寻找同时满足两个端点风险约束的最小固定抽样方案 ``(n, c)``。"""
    if not 0 < p_good < p_bad < 1:
        raise ValueError("参数必须满足 0 < p_good < p_bad < 1。")
    for n in range(1, max_n + 1):
        # 在给定 n 下，满足 P_good(X > c) <= alpha 的最小 c 即为最优接收数。
        c = int(binom.ppf(1.0 - alpha, n, p_good))
        producer = float(binom.sf(c, n, p_good))
        consumer = float(binom.cdf(c, n, p_bad))
        if producer <= alpha + 1e-13 and consumer <= beta + 1e-13:
            return FixedBinomialPlan(n, c, p_good, p_bad, producer, consumer)
    raise RuntimeError(f"在 n <= {max_n} 的范围内未找到固定抽样方案。")


def exact_sprt_performance(
    plan: SPRTPlan,
    true_rate: float,
    max_n: int = 20_000,
    residual_tolerance: float = 1e-13,
) -> dict[str, float]:
    """只传播“继续抽样”状态，精确计算操作特性 OC 与平均样本量 ASN。"""
    if not 0 <= true_rate <= 1:
        raise ValueError("真实次品率 true_rate 必须位于 [0, 1] 内。")
    active: dict[int, float] = {0: 1.0}
    accept_probability = 0.0
    reject_probability = 0.0
    expected_n = 0.0
    second_moment_n = 0.0
    stopped_at = 0

    for n in range(1, max_n + 1):
        next_active: dict[int, float] = {}
        for defects, mass in active.items():
            for new_defect, probability in ((0, 1.0 - true_rate), (1, true_rate)):
                if probability == 0.0:
                    continue
                k = defects + new_defect
                branch_mass = mass * probability
                decision = plan.decision(n, k)
                if decision == "accept":
                    accept_probability += branch_mass
                    expected_n += n * branch_mass
                    second_moment_n += n * n * branch_mass
                elif decision == "reject":
                    reject_probability += branch_mass
                    expected_n += n * branch_mass
                    second_moment_n += n * n * branch_mass
                else:
                    next_active[k] = next_active.get(k, 0.0) + branch_mass
        active = next_active
        stopped_at = n
        if sum(active.values()) <= residual_tolerance:
            break

    unresolved = float(sum(active.values()))
    if unresolved:
        expected_n += stopped_at * unresolved
        second_moment_n += stopped_at * stopped_at * unresolved
    variance_n = max(0.0, second_moment_n - expected_n * expected_n)
    return {
        "true_rate": true_rate,
        "accept_probability": accept_probability,
        "reject_probability": reject_probability,
        "unresolved_probability": unresolved,
        "average_sample_number": expected_n,
        "sample_number_sd": math.sqrt(variance_n),
        "propagation_limit": float(stopped_at),
    }


def sprt_operating_curve(plan: SPRTPlan, rates: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([exact_sprt_performance(plan, float(rate)) for rate in rates])


def exact_dual_e_performance(
    plan: DualEProcessPlan,
    true_rate: float,
    cap: int,
) -> dict[str, float]:
    """精确计算双 e-process 方案的三类决策概率和截尾平均样本量。"""
    active: dict[int, float] = {0: 1.0}
    accept_probability = 0.0
    reject_probability = 0.0
    expected_n = 0.0
    second_moment_n = 0.0
    for n in range(1, cap + 1):
        next_active: dict[int, float] = {}
        for defects, mass in active.items():
            for increment, probability in ((0, 1.0 - true_rate), (1, true_rate)):
                if probability == 0.0:
                    continue
                k = defects + increment
                branch = mass * probability
                decision = plan.decision(n, k)
                if decision == "accept":
                    accept_probability += branch
                    expected_n += n * branch
                    second_moment_n += n * n * branch
                elif decision == "reject":
                    reject_probability += branch
                    expected_n += n * branch
                    second_moment_n += n * n * branch
                else:
                    next_active[k] = next_active.get(k, 0.0) + branch
        active = next_active
    unresolved = float(sum(active.values()))
    expected_n += cap * unresolved
    second_moment_n += cap * cap * unresolved
    variance_n = max(0.0, second_moment_n - expected_n * expected_n)
    return {
        "true_rate": true_rate,
        "accept_probability": accept_probability,
        "reject_probability": reject_probability,
        "unresolved_probability": unresolved,
        "average_sample_number": expected_n,
        "sample_number_sd": math.sqrt(variance_n),
        "cap": float(cap),
    }


def dual_e_operating_curve(
    plan: DualEProcessPlan, rates: np.ndarray, cap: int
) -> pd.DataFrame:
    return pd.DataFrame(
        [exact_dual_e_performance(plan, float(rate), cap) for rate in rates]
    )


def find_minimum_common_cap(
    plan: DualEProcessPlan,
    accept_power: float = 0.90,
    reject_power: float = 0.95,
    max_cap: int = 20_000,
) -> int:
    """寻找在接收、拒收两个方向均达到设计功效的最小共同截尾样本量。"""
    active_lower: dict[int, float] = {0: 1.0}
    active_upper: dict[int, float] = {0: 1.0}
    cumulative_accept = 0.0
    cumulative_reject = 0.0
    for n in range(1, max_cap + 1):
        next_lower: dict[int, float] = {}
        for defects, mass in active_lower.items():
            for increment, probability in ((0, 1.0 - plan.p_lower), (1, plan.p_lower)):
                k = defects + increment
                branch = mass * probability
                decision = plan.decision(n, k)
                if decision == "accept":
                    cumulative_accept += branch
                elif decision == "continue":
                    next_lower[k] = next_lower.get(k, 0.0) + branch
        active_lower = next_lower

        next_upper: dict[int, float] = {}
        for defects, mass in active_upper.items():
            for increment, probability in ((0, 1.0 - plan.p_upper), (1, plan.p_upper)):
                k = defects + increment
                branch = mass * probability
                decision = plan.decision(n, k)
                if decision == "reject":
                    cumulative_reject += branch
                elif decision == "continue":
                    next_upper[k] = next_upper.get(k, 0.0) + branch
        active_upper = next_upper
        if cumulative_accept >= accept_power and cumulative_reject >= reject_power:
            return n
    raise RuntimeError(f"在上限 {max_cap} 内未找到共同截尾样本量。")


@dataclass(frozen=True)
class OneSidedFixedPlan:
    direction: Literal["accept", "reject"]
    n: int
    critical_count: int
    boundary_error: float
    design_power: float


def find_fixed_acceptance_plan(
    p0: float,
    p_good: float,
    error: float = 0.10,
    power: float = 0.90,
    max_n: int = 10_000,
) -> OneSidedFixedPlan:
    """寻找按 ``X <= c`` 接收的最小固定抽样方案。"""
    for n in range(1, max_n + 1):
        c = int(binom.ppf(error, n, p0))
        while c >= 0 and binom.cdf(c, n, p0) > error + 1e-13:
            c -= 1
        if c < 0:
            continue
        boundary_error = float(binom.cdf(c, n, p0))
        design_power = float(binom.cdf(c, n, p_good))
        if design_power >= power - 1e-13:
            return OneSidedFixedPlan("accept", n, c, boundary_error, design_power)
    raise RuntimeError(f"在 n <= {max_n} 的范围内未找到固定接收方案。")


def find_fixed_rejection_plan(
    p0: float,
    p_bad: float,
    error: float = 0.05,
    power: float = 0.95,
    max_n: int = 10_000,
) -> OneSidedFixedPlan:
    """寻找按 ``X >= r`` 拒收的最小固定抽样方案。"""
    for n in range(1, max_n + 1):
        r = int(binom.ppf(1.0 - error, n, p0)) + 1
        while r > 0 and binom.sf(r - 2, n, p0) <= error + 1e-13:
            r -= 1
        boundary_error = float(binom.sf(r - 1, n, p0))
        design_power = float(binom.sf(r - 1, n, p_bad))
        if boundary_error <= error + 1e-13 and design_power >= power - 1e-13:
            return OneSidedFixedPlan("reject", n, r, boundary_error, design_power)
    raise RuntimeError(f"在 n <= {max_n} 的范围内未找到固定拒收方案。")


def fixed_three_zone_at_n(
    n: int, p0: float, accept_error: float, reject_error: float
) -> dict[str, int | float]:
    accept_candidates = [c for c in range(n + 1) if binom.cdf(c, n, p0) <= accept_error]
    reject_candidates = [r for r in range(n + 1) if binom.sf(r - 1, n, p0) <= reject_error]
    if not accept_candidates or not reject_candidates:
        raise RuntimeError("给定样本量 n 下不存在有效的三分区判定阈值。")
    c = max(accept_candidates)
    r = min(reject_candidates)
    return {
        "n": n,
        "accept_max_defects": c,
        "reject_min_defects": r,
        "accept_boundary_error": float(binom.cdf(c, n, p0)),
        "reject_boundary_error": float(binom.sf(r - 1, n, p0)),
    }


def _log_mixture_e_values(n: int, defects: int, p0: float) -> tuple[float, float]:
    """计算 p0 两侧均匀混合分布对应的对数 e 值。

    下侧混合用于检验复合劣质原假设 ``p >= p0``，上侧混合用于检验
    质量可接受原假设 ``p <= p0``。
    """
    a = defects + 1.0
    b = n - defects + 1.0
    log_null = defects * math.log(p0) + (n - defects) * math.log1p(-p0)
    common = betaln(a, b) - log_null
    lower_mass = float(betainc(a, b, p0))
    upper_mass = float(betaincc(a, b, p0))
    log_accept = (
        common + math.log(lower_mass) - math.log(p0) if lower_mass > 0.0 else -math.inf
    )
    log_reject = (
        common + math.log(upper_mass) - math.log1p(-p0)
        if upper_mass > 0.0
        else -math.inf
    )
    return log_accept, log_reject


def mixture_confidence_sequence_boundaries(
    p0: float,
    accept_error: float,
    reject_error: float,
    max_n: int,
) -> pd.DataFrame:
    """基于单侧混合 e-process、任意时点有效且无需指定 p1 的基准方法。"""
    rows: list[dict[str, float | int]] = []
    accept_threshold = math.log(1.0 / accept_error)
    reject_threshold = math.log(1.0 / reject_error)
    for n in range(1, max_n + 1):
        accept_values: list[int] = []
        reject_values: list[int] = []
        for defects in range(n + 1):
            log_accept, log_reject = _log_mixture_e_values(n, defects, p0)
            if log_accept >= accept_threshold:
                accept_values.append(defects)
            if log_reject >= reject_threshold:
                reject_values.append(defects)
        rows.append(
            {
                "n": n,
                "accept_max_defects": max(accept_values) if accept_values else np.nan,
                "reject_min_defects": min(reject_values) if reject_values else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """单独运行问题一，并把核心抽样结果写入 JSON。"""
    import argparse
    import json
    from pathlib import Path

    from b_problem.data import load_problem_config

    parser = argparse.ArgumentParser(description="问题一：序贯抽样检验方案")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="B 题项目根目录。",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_problem_config(root / "config" / "problem.yaml")
    sampling = config["sampling"]

    p0 = float(sampling["nominal_rate"])
    p_lower = float(sampling["good_design_rate"])
    p_upper = float(sampling["bad_design_rate"])
    accept_error = 1.0 - float(sampling["accept_confidence"])
    reject_error = 1.0 - float(sampling["reject_confidence"])
    cap = int(sampling["common_cap"])

    print("[问题一] 正在计算序贯接收、拒收边界及精确 OC/ASN……")
    plan = DualEProcessPlan(p_lower, p0, p_upper, accept_error, reject_error)
    minimum_cap = find_minimum_common_cap(plan)
    key_rates = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20)
    key_results = [exact_dual_e_performance(plan, rate, cap) for rate in key_rates]
    fixed_accept = find_fixed_acceptance_plan(p0, p_lower, accept_error, 0.90)
    fixed_reject = find_fixed_rejection_plan(p0, p_upper, reject_error, 0.95)
    boundaries = plan.integer_boundaries(cap)

    summary = {
        "minimum_common_cap": minimum_cap,
        "operational_cap": cap,
        "fixed_accept": fixed_accept.__dict__,
        "fixed_reject": fixed_reject.__dict__,
        "boundary_at_700": {
            key: None if pd.isna(value) else float(value)
            for key, value in boundaries.iloc[-1].items()
        },
        "key_results": key_results,
    }
    output = root / "outputs" / "data" / "problem1_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[问题一] 最小共同截尾样本量：{minimum_cap}；工程上限：{cap}")
    print(
        f"[问题一] 固定接收方案：(n,c)=({fixed_accept.n},{fixed_accept.critical_count})；"
        f"固定拒收方案：(n,r)=({fixed_reject.n},{fixed_reject.critical_count})"
    )
    print(f"[问题一] 结果已写入：{output}")


if __name__ == "__main__":
    main()
