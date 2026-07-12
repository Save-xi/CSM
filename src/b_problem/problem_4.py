from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import beta, qmc

from .problem_3 import (
    MultiStagePolicy,
    all_policy_matrix,
    vectorized_policy_costs,
)
from .data import MultiStageSpec, TwoComponentCase
from .problem_2 import (
    TwoComponentPolicy,
    canonical_best,
    case_with_rates,
    enumerate_policies,
    evaluate_policy,
)


@dataclass(frozen=True)
class BetaPosterior:
    """记录单个次品率参数的 Beta 后验分布。"""
    label: str
    nominal_rate: float
    sample_size: int
    defects: int
    prior_alpha: float
    prior_beta: float

    @property
    def alpha(self) -> float:
        return self.prior_alpha + self.defects

    @property
    def beta(self) -> float:
        return self.prior_beta + self.sample_size - self.defects

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        tail = (1.0 - level) / 2.0
        return (
            float(beta.ppf(tail, self.alpha, self.beta)),
            float(beta.ppf(1.0 - tail, self.alpha, self.beta)),
        )

    def as_record(self) -> dict[str, float | int | str]:
        lower, upper = self.interval()
        return {
            "parameter": self.label,
            "nominal_rate": self.nominal_rate,
            "sample_size": self.sample_size,
            "defects": self.defects,
            "posterior_alpha": self.alpha,
            "posterior_beta": self.beta,
            "posterior_mean": self.mean,
            "credible_lower_95": lower,
            "credible_upper_95": upper,
        }


def posterior_from_nominal(
    label: str,
    rate: float,
    sample_size: int,
    prior_alpha: float = 0.5,
    prior_beta: float = 0.5,
) -> BetaPosterior:
    """在题目未给原始样本时，按标称次品率构造可复算的校准后验。"""
    defects = int(round(rate * sample_size))
    return BetaPosterior(label, rate, sample_size, defects, prior_alpha, prior_beta)


def _sobol_beta_samples(
    posteriors: list[BetaPosterior], scenarios: int, seed: int
) -> np.ndarray:
    """使用扰动 Sobol 序列生成联合后验次品率场景。"""
    dimension = len(posteriors)
    sampler = qmc.Sobol(d=dimension, scramble=True, seed=seed)
    if scenarios > 0 and scenarios & (scenarios - 1) == 0:
        uniforms = sampler.random_base2(int(math.log2(scenarios)))
    else:
        uniforms = sampler.random(scenarios)
    uniforms = np.clip(uniforms, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
    samples = np.empty_like(uniforms)
    for index, posterior in enumerate(posteriors):
        samples[:, index] = beta.ppf(
            uniforms[:, index], posterior.alpha, posterior.beta
        )
    return samples


def q2_posteriors(
    case: TwoComponentCase,
    sample_size: int,
    prior_alpha: float,
    prior_beta: float,
) -> list[BetaPosterior]:
    return [
        posterior_from_nominal(
            f"case{case.case}_component1",
            case.component1.defect_rate,
            sample_size,
            prior_alpha,
            prior_beta,
        ),
        posterior_from_nominal(
            f"case{case.case}_component2",
            case.component2.defect_rate,
            sample_size,
            prior_alpha,
            prior_beta,
        ),
        posterior_from_nominal(
            f"case{case.case}_product",
            case.product.defect_rate,
            sample_size,
            prior_alpha,
            prior_beta,
        ),
    ]


def _risk_record(samples: np.ndarray) -> dict[str, float]:
    q05 = float(np.quantile(samples, 0.05))
    lower_tail = samples[samples <= q05 + 1e-12]
    return {
        "posterior_mean_profit": float(np.mean(samples)),
        "posterior_sd_profit": float(np.std(samples, ddof=1)),
        "profit_q05": q05,
        "profit_q50": float(np.quantile(samples, 0.50)),
        "profit_q95": float(np.quantile(samples, 0.95)),
        "lower_tail_mean_05": float(np.mean(lower_tail)),
    }


def optimize_q2_posterior(
    case: TwoComponentCase,
    sample_size: int,
    prior_alpha: float,
    prior_beta: float,
    scenarios: int,
    seed: int,
) -> dict[str, object]:
    """在 Beta 后验场景下重新优化问题二的 64 种决策方案。"""
    posteriors = q2_posteriors(case, sample_size, prior_alpha, prior_beta)
    rates = _sobol_beta_samples(posteriors, scenarios, seed + case.case)
    policies = [
        TwoComponentPolicy.from_iterable(bits)
        for bits in itertools.product((0, 1), repeat=6)
    ]
    profits = np.full((scenarios, len(policies)), -np.inf, dtype=float)
    proper_mask = np.ones(len(policies), dtype=bool)
    for scenario_index, (p1, p2, pf) in enumerate(rates):
        scenario_case = case_with_rates(case, float(p1), float(p2), float(pf))
        for policy_index, policy in enumerate(policies):
            if scenario_index > 0 and not proper_mask[policy_index]:
                continue
            evaluation = evaluate_policy(scenario_case, policy)
            proper_mask[policy_index] = evaluation.proper
            if evaluation.proper:
                profits[scenario_index, policy_index] = evaluation.expected_profit

    mean_profit = np.where(proper_mask, profits.mean(axis=0), -np.inf)
    best_value = float(np.max(mean_profit))
    tied = np.flatnonzero(np.isclose(mean_profit, best_value, atol=1e-10, rtol=0.0))
    best_index = min(
        tied,
        key=lambda index: (policies[int(index)].active_decisions, policies[int(index)].code),
    )
    scenario_best = np.argmax(profits, axis=1)
    optimal_frequency = np.bincount(scenario_best, minlength=len(policies)) / scenarios

    _, nominal_evaluations = enumerate_policies(case)
    nominal_best = canonical_best(nominal_evaluations)
    nominal_index = policies.index(nominal_best.policy)
    comparison_indices = sorted(
        set(
            [best_index, nominal_index]
            + list(np.argsort(mean_profit)[-10:])
            + list(np.argsort(optimal_frequency)[-10:])
        )
    )
    rows: list[dict[str, float | str | int]] = []
    for index in comparison_indices:
        if not proper_mask[index]:
            continue
        record: dict[str, float | str | int] = {
            "case": case.case,
            "policy": policies[index].code,
            "posterior_optimal_probability": float(optimal_frequency[index]),
        }
        record.update(_risk_record(profits[:, index]))
        rows.append(record)
    risk_table = pd.DataFrame(rows).sort_values(
        ["posterior_mean_profit", "policy"], ascending=[False, True]
    )
    return {
        "posteriors": posteriors,
        "rates": rates,
        "policies": policies,
        "profit_matrix": profits,
        "best_policy": policies[best_index],
        "nominal_best_policy": nominal_best.policy,
        "risk_table": risk_table.reset_index(drop=True),
        "best_profit_samples": profits[:, best_index],
    }


def q3_posteriors(
    spec: MultiStageSpec,
    sample_size: int,
    prior_alpha: float,
    prior_beta: float,
) -> list[BetaPosterior]:
    posteriors = [
        posterior_from_nominal(
            component.name,
            component.defect_rate,
            sample_size,
            prior_alpha,
            prior_beta,
        )
        for component in spec.components
    ]
    posteriors.extend(
        posterior_from_nominal(
            semi.name,
            semi.defect_rate,
            sample_size,
            prior_alpha,
            prior_beta,
        )
        for semi in spec.semiproducts
    )
    posteriors.append(
        posterior_from_nominal(
            spec.final.name,
            spec.final.defect_rate,
            sample_size,
            prior_alpha,
            prior_beta,
        )
    )
    return posteriors


def optimize_q3_posterior(
    spec: MultiStageSpec,
    sample_size: int,
    prior_alpha: float,
    prior_beta: float,
    scenarios: int,
    seed: int,
) -> dict[str, object]:
    """在 Beta 后验场景下重新优化问题三的 65536 种决策方案。"""
    posteriors = q3_posteriors(spec, sample_size, prior_alpha, prior_beta)
    rates = _sobol_beta_samples(posteriors, scenarios, seed + 300)
    policies = all_policy_matrix()
    sum_profit = np.zeros(len(policies), dtype=float)
    proper_mask: np.ndarray | None = None
    optimal_counts = np.zeros(len(policies), dtype=np.int64)

    for scenario in rates:
        costs, proper = vectorized_policy_costs(
            spec,
            policies,
            component_rates=scenario[:8],
            semi_rates=scenario[8:11],
            final_rate=float(scenario[11]),
        )
        if proper_mask is None:
            proper_mask = proper
        profits = np.where(proper, spec.price - costs, -np.inf)
        sum_profit[proper] += profits[proper]
        optimal_counts[int(np.argmax(profits))] += 1

    assert proper_mask is not None
    mean_profit = np.where(proper_mask, sum_profit / scenarios, -np.inf)
    best_value = float(np.max(mean_profit))
    tied = np.flatnonzero(np.isclose(mean_profit, best_value, atol=1e-10, rtol=0.0))
    best_index = min(
        tied,
        key=lambda index: (int(policies[int(index)].sum()), tuple(policies[int(index)])),
    )
    best_policy = MultiStagePolicy.from_iterable(policies[best_index])

    nominal_costs, nominal_proper = vectorized_policy_costs(spec, policies)
    nominal_index = int(np.argmin(np.where(nominal_proper, nominal_costs, np.inf)))
    optimal_frequency = optimal_counts / scenarios
    comparison_indices = sorted(
        set(
            [best_index, nominal_index]
            + list(np.argsort(mean_profit)[-10:])
            + list(np.argsort(optimal_frequency)[-10:])
        )
    )
    samples_by_index = {
        index: np.empty(scenarios, dtype=float) for index in comparison_indices
    }
    for scenario_index, scenario in enumerate(rates):
        selected = policies[comparison_indices]
        costs, proper = vectorized_policy_costs(
            spec,
            selected,
            component_rates=scenario[:8],
            semi_rates=scenario[8:11],
            final_rate=float(scenario[11]),
        )
        for local_index, policy_index in enumerate(comparison_indices):
            samples_by_index[policy_index][scenario_index] = (
                spec.price - costs[local_index] if proper[local_index] else -np.inf
            )

    rows: list[dict[str, float | str]] = []
    for index in comparison_indices:
        if not proper_mask[index]:
            continue
        record: dict[str, float | str] = {
            "policy": MultiStagePolicy.from_iterable(policies[index]).code,
            "posterior_optimal_probability": float(optimal_frequency[index]),
        }
        record.update(_risk_record(samples_by_index[index]))
        rows.append(record)
    risk_table = pd.DataFrame(rows).sort_values(
        ["posterior_mean_profit", "policy"], ascending=[False, True]
    )
    return {
        "posteriors": posteriors,
        "rates": rates,
        "best_policy": best_policy,
        "nominal_best_policy": MultiStagePolicy.from_iterable(policies[nominal_index]),
        "risk_table": risk_table.reset_index(drop=True),
        "best_profit_samples": samples_by_index[best_index],
    }


def posterior_table(posteriors: list[BetaPosterior]) -> pd.DataFrame:
    """汇总后验均值、95% 可信区间及样本信息。"""
    return pd.DataFrame([posterior.as_record() for posterior in posteriors])


def main() -> None:
    """单独运行问题四，用 Beta 后验场景重新求解问题二和问题三。"""
    import argparse
    import json
    from pathlib import Path

    from b_problem.data import (
        load_problem_config,
        multistage_spec,
        two_component_cases,
    )

    parser = argparse.ArgumentParser(description="问题四：次品率估计不确定性下的后验决策")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="B 题项目根目录。",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_problem_config(root / "config" / "problem.yaml")
    bayes_config = config["bayes"]
    seed = int(config["runtime"]["seed"])
    sample_size = int(bayes_config["sample_size_per_rate"])
    prior_alpha = float(bayes_config["prior_alpha"])
    prior_beta = float(bayes_config["prior_beta"])
    scenarios = int(bayes_config["scenarios"])

    print(f"[问题四] 正在用 {scenarios} 个 Sobol 后验场景重算问题二……")
    q2_rows: list[dict[str, float | int | str | bool]] = []
    for case in two_component_cases(config):
        result = optimize_q2_posterior(
            case,
            sample_size,
            prior_alpha,
            prior_beta,
            scenarios,
            seed,
        )
        best_code = result["best_policy"].code
        risk = result["risk_table"]
        best_risk = risk.loc[risk["policy"] == best_code].iloc[0]
        q2_rows.append(
            {
                "case": case.case,
                "nominal_policy": result["nominal_best_policy"].code,
                "posterior_policy": best_code,
                "policy_changed": result["nominal_best_policy"].code != best_code,
                "posterior_mean_profit": float(best_risk["posterior_mean_profit"]),
                "profit_q05": float(best_risk["profit_q05"]),
                "profit_q95": float(best_risk["profit_q95"]),
            }
        )
        print(f"  情形 {case.case}：后验最优策略 {best_code}")

    print("[问题四] 正在重算问题三的多工序策略……")
    q3_result = optimize_q3_posterior(
        multistage_spec(config),
        sample_size,
        prior_alpha,
        prior_beta,
        scenarios,
        seed,
    )
    q3_code = q3_result["best_policy"].code
    q3_risk = q3_result["risk_table"]
    q3_best = q3_risk.loc[q3_risk["policy"] == q3_code].iloc[0]
    summary = {
        "sample_size_per_rate": sample_size,
        "scenarios": scenarios,
        "problem2": q2_rows,
        "problem3": {
            "nominal_policy": q3_result["nominal_best_policy"].code,
            "posterior_policy": q3_code,
            "posterior_mean_profit": float(q3_best["posterior_mean_profit"]),
            "profit_q05": float(q3_best["profit_q05"]),
            "profit_q95": float(q3_best["profit_q95"]),
        },
    }
    output = root / "outputs" / "data" / "problem4_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[问题四] 问题三后验最优策略：{q3_code}")
    print(f"[问题四] 结果已写入：{output}")


if __name__ == "__main__":
    main()
