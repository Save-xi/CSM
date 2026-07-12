from __future__ import annotations

import pytest

from b_problem.problem_3 import enumerate_multistage_policies
from b_problem.problem_4 import posterior_from_nominal
from b_problem.data import multistage_spec, two_component_cases
from b_problem.simulation import simulate_multistage_optimum, simulate_two_component_policy
from b_problem.problem_2 import canonical_best, enumerate_policies


def test_jeffreys_posterior() -> None:
    posterior = posterior_from_nominal("p", 0.10, 200, 0.5, 0.5)
    assert posterior.defects == 20
    assert posterior.alpha == 20.5
    assert posterior.beta == 180.5
    lower, upper = posterior.interval()
    assert lower < posterior.mean < upper


def test_q2_simulation_matches_analytic(config) -> None:
    case = two_component_cases(config)[0]
    _, evaluations = enumerate_policies(case)
    best = canonical_best(evaluations)
    simulation, _ = simulate_two_component_policy(case, best.policy, 20_000, 12345)
    error = abs(simulation["simulated_profit"] - best.expected_profit)
    assert error <= 4.5 * simulation["profit_standard_error"]


def test_q3_simulation_matches_analytic(config) -> None:
    spec = multistage_spec(config)
    _, best = enumerate_multistage_policies(spec)
    simulation, _ = simulate_multistage_optimum(spec, best.policy, 20_000, 54321)
    error = abs(simulation["simulated_profit"] - best.expected_profit)
    assert error <= 4.5 * simulation["profit_standard_error"]
