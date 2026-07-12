from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from .problem_3 import (
    enumerate_multistage_policies,
    optimize_by_tree_dp,
)
from .problem_4 import (
    optimize_q2_posterior,
    optimize_q3_posterior,
    posterior_table,
)
from .data import load_problem_config, multistage_spec, two_component_cases
from .plotting import (
    plot_assembly_tree,
    plot_overall_modeling_framework,
    plot_posterior_intervals,
    plot_posterior_profit,
    plot_q2_cost_breakdown,
    plot_q2_posterior_profit_intervals,
    plot_q2_profit_landscape,
    plot_q2_strategy_matrix,
    plot_q3_cost_breakdown,
    plot_q3_optimality_evidence,
    plot_q3_top_policies,
    plot_sampling_boundaries,
    plot_sampling_oc_asn,
    plot_sampling_sensitivity,
    plot_validation,
    plot_validation_standardized_residuals,
)
from .problem_1 import (
    DualEProcessPlan,
    dual_e_operating_curve,
    exact_dual_e_performance,
    find_fixed_acceptance_plan,
    find_fixed_rejection_plan,
    find_minimum_common_cap,
    fixed_three_zone_at_n,
)
from .simulation import simulate_multistage_optimum, simulate_two_component_policy
from .problem_2 import canonical_best, enumerate_policies


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"无法序列化对象类型：{type(value)!r}。")


def _write_table(
    frame: pd.DataFrame,
    stem: str,
    table_dir: Path,
    latex_frame: pd.DataFrame | None = None,
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
    rendered = frame if latex_frame is None else latex_frame
    latex = rendered.to_latex(
        index=False,
        escape=True,
        float_format=lambda value: f"{value:.4f}",
        na_rep="--",
    )
    (table_dir / f"{stem}.tex").write_text(latex, encoding="utf-8")


def run_all(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    config = load_problem_config(root / "config" / "problem.yaml")
    figures = root / "outputs" / "figures"
    tables = root / "outputs" / "tables"
    data_dir = root / "outputs" / "data"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    plot_overall_modeling_framework(figures / "overall_modeling_framework.png")

    # ------------------------------------------------------------------ 问题一
    sampling_cfg = config["sampling"]
    p0 = float(sampling_cfg["nominal_rate"])
    p_lower = float(sampling_cfg["good_design_rate"])
    p_upper = float(sampling_cfg["bad_design_rate"])
    accept_error = 1.0 - float(sampling_cfg["accept_confidence"])
    reject_error = 1.0 - float(sampling_cfg["reject_confidence"])
    cap = int(sampling_cfg["common_cap"])
    plan = DualEProcessPlan(p_lower, p0, p_upper, accept_error, reject_error)
    minimum_cap = find_minimum_common_cap(plan)
    boundaries = plan.integer_boundaries(cap)
    rates = np.linspace(0.01, 0.25, 49)
    curve = dual_e_operating_curve(plan, rates, cap)
    key_rates = np.array([0.05, 0.08, 0.10, 0.12, 0.15, 0.20])
    q1_key = pd.DataFrame(
        [exact_dual_e_performance(plan, float(rate), cap) for rate in key_rates]
    )
    fixed_accept = find_fixed_acceptance_plan(p0, p_lower, accept_error, 0.90)
    fixed_reject = find_fixed_rejection_plan(p0, p_upper, reject_error, 0.95)
    fixed_unified = fixed_three_zone_at_n(
        fixed_reject.n, p0, accept_error, reject_error
    )
    fixed_table = pd.DataFrame(
        [
            {
                "plan": "fixed_accept",
                "n": fixed_accept.n,
                "accept_max_defects": fixed_accept.critical_count,
                "reject_min_defects": np.nan,
                "boundary_error": fixed_accept.boundary_error,
                "design_power": fixed_accept.design_power,
            },
            {
                "plan": "fixed_reject",
                "n": fixed_reject.n,
                "accept_max_defects": np.nan,
                "reject_min_defects": fixed_reject.critical_count,
                "boundary_error": fixed_reject.boundary_error,
                "design_power": fixed_reject.design_power,
            },
            {
                "plan": "unified_three_zone",
                "n": fixed_unified["n"],
                "accept_max_defects": fixed_unified["accept_max_defects"],
                "reject_min_defects": fixed_unified["reject_min_defects"],
                "boundary_error": max(
                    fixed_unified["accept_boundary_error"],
                    fixed_unified["reject_boundary_error"],
                ),
                "design_power": np.nan,
            },
        ]
    )
    sensitivity_rows: list[dict[str, float | int]] = []
    for delta in (0.02, 0.03, 0.04, 0.05):
        local = DualEProcessPlan(p0 - delta, p0, p0 + delta, accept_error, reject_error)
        local_cap = find_minimum_common_cap(local, max_cap=10_000)
        lower_perf = exact_dual_e_performance(local, p0 - delta, local_cap)
        upper_perf = exact_dual_e_performance(local, p0 + delta, local_cap)
        local_fixed_accept = find_fixed_acceptance_plan(
            p0, p0 - delta, accept_error, 0.90
        )
        local_fixed_reject = find_fixed_rejection_plan(
            p0, p0 + delta, reject_error, 0.95
        )
        sensitivity_rows.append(
            {
                "delta": delta,
                "p_lower": p0 - delta,
                "p_upper": p0 + delta,
                "minimum_common_cap": local_cap,
                "sequential_asn_lower": lower_perf["average_sample_number"],
                "sequential_asn_upper": upper_perf["average_sample_number"],
                "fixed_accept_n": local_fixed_accept.n,
                "fixed_reject_n": local_fixed_reject.n,
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    boundaries.to_csv(data_dir / "problem1_boundaries.csv", index=False, encoding="utf-8-sig")
    curve.to_csv(data_dir / "problem1_oc_asn_curve.csv", index=False, encoding="utf-8-sig")
    _write_table(
        q1_key,
        "problem1_key_results",
        tables,
        q1_key.rename(
            columns={
                "true_rate": "真实次品率",
                "accept_probability": "接收概率",
                "reject_probability": "拒收概率",
                "unresolved_probability": "未决概率",
                "average_sample_number": "ASN",
                "sample_number_sd": "样本量标准差",
                "cap": "上限",
            }
        ),
    )
    _write_table(fixed_table, "problem1_fixed_plans", tables)
    _write_table(sensitivity, "problem1_tolerance_sensitivity", tables)
    plot_sampling_boundaries(boundaries, figures / "problem1_sequential_boundaries.png")
    plot_sampling_oc_asn(curve, fixed_reject.n, figures / "problem1_oc_asn.png")
    plot_sampling_sensitivity(sensitivity, figures / "problem1_tolerance_sensitivity.png")
    summary["problem1"] = {
        "minimum_common_cap": minimum_cap,
        "operational_cap": cap,
        "fixed_accept": fixed_accept.__dict__,
        "fixed_reject": fixed_reject.__dict__,
        "unified_fixed": fixed_unified,
        "key_results": q1_key.to_dict(orient="records"),
    }

    # ------------------------------------------------------------------ 问题二
    cases = two_component_cases(config)
    seed = int(config["runtime"]["seed"])
    replications = int(config["runtime"]["simulation_replications"])
    q2_best_rows: list[dict[str, Any]] = []
    q2_cost_rows: list[dict[str, Any]] = []
    q2_validation_rows: list[dict[str, Any]] = []
    q2_frames: list[pd.DataFrame] = []
    q2_top: list[pd.DataFrame] = []
    nominal_best_by_case: dict[int, Any] = {}
    for case in cases:
        frame, evaluations = enumerate_policies(case)
        best = canonical_best(evaluations)
        nominal_best_by_case[case.case] = best
        q2_frames.append(frame)
        q2_top.append(frame.loc[frame["proper"]].head(10))
        row: dict[str, Any] = {
            "case": case.case,
            "policy": best.policy.code,
            "expected_cost": best.expected_cost,
            "expected_profit": best.expected_profit,
            "assembly_attempts": best.metrics["assembly"],
            "customer_returns": best.metrics["customer_return"],
            "market_defect_share": best.metrics["customer_return"]
            / best.metrics["shipment"],
            "factory_rejects": best.metrics["detected_failure"],
            "disassemblies": best.metrics["disassembly"],
            "proper_policy_count": sum(evaluation.proper for evaluation in evaluations),
        }
        for index, bit in enumerate(best.policy.bits):
            row[f"bit_{index}"] = bit
        q2_best_rows.append(row)
        cost_row = {"case": case.case, **best.cost_breakdown}
        q2_cost_rows.append(cost_row)

        simulation, _ = simulate_two_component_policy(
            case, best.policy, replications, seed + case.case
        )
        q2_validation_rows.append(
            {
                "case": case.case,
                "label": f"情形{case.case}",
                "policy": best.policy.code,
                "analytic_profit": best.expected_profit,
                **simulation,
            }
        )
    q2_best = pd.DataFrame(q2_best_rows)
    q2_costs = pd.DataFrame(q2_cost_rows)
    q2_validation = pd.DataFrame(q2_validation_rows)
    q2_all = pd.concat(q2_frames, ignore_index=True)
    q2_top10 = pd.concat(q2_top, ignore_index=True)
    q2_latex = q2_best[
        [
            "case",
            "policy",
            "expected_profit",
            "expected_cost",
            "assembly_attempts",
            "customer_returns",
            "market_defect_share",
        ]
    ].rename(
        columns={
            "case": "情形",
            "policy": "代表位串",
            "expected_profit": "期望利润",
            "expected_cost": "期望成本",
            "assembly_attempts": "装配次数",
            "customer_returns": "退货数",
            "market_defect_share": "市场次品占比",
        }
    )
    _write_table(q2_best, "problem2_optimal_policies", tables, q2_latex)
    _write_table(q2_costs, "problem2_cost_breakdown", tables)
    _write_table(q2_validation, "problem2_simulation_validation", tables)
    _write_table(q2_top10, "problem2_top10_policies", tables)
    plot_q2_strategy_matrix(q2_best, figures / "problem2_strategy_matrix.png")
    plot_q2_profit_landscape(q2_all, figures / "problem2_profit_landscape.png")
    plot_q2_cost_breakdown(
        q2_costs,
        figures / "problem2_cost_breakdown.png",
        q2_best,
    )
    plot_validation(q2_validation, figures / "problem2_analytic_vs_simulation.png", "问题 2：解析模型与 10 万次仿真交叉验证")
    summary["problem2"] = q2_best.to_dict(orient="records")

    # ------------------------------------------------------------------ 问题三
    spec = multistage_spec(config)
    start = time.perf_counter()
    dp_best, frontier_sizes = optimize_by_tree_dp(spec)
    dp_seconds = time.perf_counter() - start
    start = time.perf_counter()
    q3_all, enum_best = enumerate_multistage_policies(spec)
    enum_seconds = time.perf_counter() - start
    if dp_best.policy != enum_best.policy or not np.isclose(
        dp_best.expected_profit, enum_best.expected_profit
    ):
        raise AssertionError("树形动态规划与完整枚举结果不一致。")
    q3_simulation, _ = simulate_multistage_optimum(
        spec, enum_best.policy, replications, seed + 300
    )
    q3_cost_labels = {
        "component_purchase": "零配件采购",
        "component_inspection": "零配件检测",
        "semi_assembly": "半成品装配",
        "semi_inspection": "半成品检测",
        "semi_disassembly": "半成品拆解",
        "final_assembly": "成品装配",
        "final_inspection": "成品检测",
        "final_disassembly": "成品拆解",
        "exchange_loss": "调换损失",
    }
    q3_costs = pd.DataFrame(
        [
            {"item": q3_cost_labels[key], "cost": value}
            for key, value in enum_best.cost_breakdown.items()
        ]
    )
    q3_summary = pd.DataFrame(
        [
            {
                "policy": enum_best.policy.code,
                "expected_cost_per_good_delivery": enum_best.expected_cost,
                "expected_profit_per_good_delivery": enum_best.expected_profit,
                "proper_policies": int(q3_all["proper"].sum()),
                "total_policies": len(q3_all),
                "second_best_profit": float(q3_all.loc[1, "expected_profit"]),
                "optimality_gap_to_second": enum_best.expected_profit
                - float(q3_all.loc[1, "expected_profit"]),
                "dp_seconds": dp_seconds,
                "enumeration_seconds": enum_seconds,
            }
        ]
    )
    q3_validation = pd.DataFrame(
        [
            {
                "label": "问题3",
                "analytic_profit": enum_best.expected_profit,
                **q3_simulation,
            }
        ]
    )
    _write_table(q3_summary, "problem3_optimal_summary", tables)
    _write_table(q3_costs, "problem3_cost_breakdown", tables)
    _write_table(q3_all.head(10), "problem3_top10_policies", tables)
    _write_table(q3_validation, "problem3_simulation_validation", tables)
    plot_assembly_tree(figures / "problem3_assembly_tree.png")
    plot_q3_cost_breakdown(q3_costs, figures / "problem3_cost_breakdown.png")
    plot_q3_top_policies(q3_all, figures / "problem3_top10_policies.png")
    plot_q3_optimality_evidence(
        q3_costs,
        q3_all,
        figures / "problem3_optimality_evidence.png",
    )
    plot_validation(q3_validation, figures / "problem3_analytic_vs_simulation.png", "问题 3：解析模型与 10 万次仿真交叉验证")
    validation_all = pd.concat([q2_validation, q3_validation], ignore_index=True)
    plot_validation_standardized_residuals(
        validation_all,
        figures / "validation_standardized_residuals.png",
    )
    summary["problem3"] = {
        **q3_summary.iloc[0].to_dict(),
        "frontier_sizes": frontier_sizes,
        "events": enum_best.events,
        "cost_breakdown": enum_best.cost_breakdown,
    }

    # ------------------------------------------------------------------ 问题四
    bayes_cfg = config["bayes"]
    sample_size = int(bayes_cfg["sample_size_per_rate"])
    prior_alpha = float(bayes_cfg["prior_alpha"])
    prior_beta = float(bayes_cfg["prior_beta"])
    scenarios = int(bayes_cfg["scenarios"])
    q4_q2_rows: list[dict[str, Any]] = []
    q4_q2_posterior_rows: list[pd.DataFrame] = []
    for case in cases:
        result = optimize_q2_posterior(
            case,
            sample_size,
            prior_alpha,
            prior_beta,
            scenarios,
            seed,
        )
        post_table = posterior_table(result["posteriors"])
        q4_q2_posterior_rows.append(post_table)
        risk = result["risk_table"]
        best_code = result["best_policy"].code
        best_risk = risk.loc[risk["policy"] == best_code].iloc[0]
        q4_q2_rows.append(
            {
                "case": case.case,
                "nominal_policy": result["nominal_best_policy"].code,
                "posterior_policy": best_code,
                "policy_changed": result["nominal_best_policy"].code != best_code,
                "posterior_mean_profit": best_risk["posterior_mean_profit"],
                "profit_q05": best_risk["profit_q05"],
                "profit_q95": best_risk["profit_q95"],
                "lower_tail_mean_05": best_risk["lower_tail_mean_05"],
                "posterior_optimal_probability": best_risk[
                    "posterior_optimal_probability"
                ],
            }
        )
        _write_table(
            risk,
            f"problem4_case{case.case}_posterior_policy_risk",
            tables,
        )
    q4_q2 = pd.DataFrame(q4_q2_rows)
    q4_q2_posteriors = pd.concat(q4_q2_posterior_rows, ignore_index=True)

    q4_q3_result = optimize_q3_posterior(
        spec,
        sample_size,
        prior_alpha,
        prior_beta,
        scenarios,
        seed,
    )
    q4_q3_risk = q4_q3_result["risk_table"]
    q4_q3_best_code = q4_q3_result["best_policy"].code
    q4_q3_best_risk = q4_q3_risk.loc[
        q4_q3_risk["policy"] == q4_q3_best_code
    ].iloc[0]
    q4_q3 = pd.DataFrame(
        [
            {
                "nominal_policy": q4_q3_result["nominal_best_policy"].code,
                "posterior_policy": q4_q3_best_code,
                "policy_changed": q4_q3_result["nominal_best_policy"].code
                != q4_q3_best_code,
                "posterior_mean_profit": q4_q3_best_risk["posterior_mean_profit"],
                "profit_q05": q4_q3_best_risk["profit_q05"],
                "profit_q95": q4_q3_best_risk["profit_q95"],
                "lower_tail_mean_05": q4_q3_best_risk["lower_tail_mean_05"],
                "posterior_optimal_probability": q4_q3_best_risk[
                    "posterior_optimal_probability"
                ],
            }
        ]
    )
    q4_q3_posteriors = posterior_table(q4_q3_result["posteriors"])
    _write_table(q4_q2, "problem4_q2_posterior_decisions", tables)
    _write_table(q4_q2_posteriors, "problem4_q2_posterior_parameters", tables)
    _write_table(q4_q3, "problem4_q3_posterior_decision", tables)
    _write_table(q4_q3_posteriors, "problem4_q3_posterior_parameters", tables)
    _write_table(q4_q3_risk, "problem4_q3_posterior_policy_risk", tables)
    plot_posterior_intervals(
        q4_q2_posteriors,
        figures / "problem4_q2_posterior_intervals.png",
        "问题 2 各次品率的 Beta 后验区间",
    )
    plot_posterior_intervals(
        q4_q3_posteriors,
        figures / "problem4_q3_posterior_intervals.png",
        "问题 3 各次品率的 Beta 后验区间",
    )
    plot_q2_posterior_profit_intervals(
        q4_q2,
        figures / "problem4_q2_profit_intervals.png",
        q2_best,
    )
    plot_posterior_profit(
        np.asarray(q4_q3_result["best_profit_samples"]),
        figures / "problem4_q3_posterior_profit.png",
        "问题 3 后验最优策略的利润不确定性",
        nominal_value=enum_best.expected_profit,
        lower_tail_mean=float(q4_q3_best_risk["lower_tail_mean_05"]),
    )
    summary["problem4"] = {
        "sample_size_per_rate": sample_size,
        "prior": [prior_alpha, prior_beta],
        "scenarios": scenarios,
        "problem2": q4_q2.to_dict(orient="records"),
        "problem3": q4_q3.iloc[0].to_dict(),
    }

    (data_dir / "results_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return summary
