from __future__ import annotations

import pytest

from b_problem.problem_1 import (
    DualEProcessPlan,
    exact_dual_e_performance,
    find_fixed_acceptance_plan,
    find_fixed_rejection_plan,
    find_minimum_common_cap,
)


def test_problem1_boundaries_and_cap() -> None:
    plan = DualEProcessPlan(0.05, 0.10, 0.15, 0.10, 0.05)
    boundaries = plan.integer_boundaries(700)
    row = boundaries.iloc[-1]
    assert row["accept_max_defects"] == 47
    assert row["reject_min_defects"] == 93
    assert find_minimum_common_cap(plan) == 689


def test_problem1_error_and_power() -> None:
    plan = DualEProcessPlan(0.05, 0.10, 0.15, 0.10, 0.05)
    at_boundary = exact_dual_e_performance(plan, 0.10, 700)
    good = exact_dual_e_performance(plan, 0.05, 700)
    bad = exact_dual_e_performance(plan, 0.15, 700)
    assert at_boundary["accept_probability"] <= 0.10
    assert at_boundary["reject_probability"] <= 0.05
    assert good["accept_probability"] >= 0.90
    assert bad["reject_probability"] >= 0.95
    assert good["average_sample_number"] == pytest.approx(138.72103848, rel=1e-9)


def test_fixed_binomial_benchmarks() -> None:
    accept = find_fixed_acceptance_plan(0.10, 0.05)
    reject = find_fixed_rejection_plan(0.10, 0.15)
    assert (accept.n, accept.critical_count) == (187, 13)
    assert (reject.n, reject.critical_count) == (474, 59)
