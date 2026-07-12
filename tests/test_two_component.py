from __future__ import annotations

import numpy as np
import pytest

from b_problem.data import two_component_cases
from b_problem.problem_2 import canonical_best, enumerate_policies


EXPECTED = {
    1: ("100101", 18.9222222222),
    2: ("110100", 12.0),
    3: ("101101", 16.5888888889),
    4: ("111100", 14.75),
    5: ("010110", 15.45),
    6: ("000000", 21.6786703601),
}


@pytest.mark.parametrize("case_number", range(1, 7))
def test_official_case_optima(config, case_number: int) -> None:
    case = two_component_cases(config)[case_number - 1]
    _, evaluations = enumerate_policies(case)
    best = canonical_best(evaluations)
    code, profit = EXPECTED[case_number]
    assert best.policy.code == code
    assert best.expected_profit == pytest.approx(profit, abs=1e-9)
    assert sum(not evaluation.proper for evaluation in evaluations) == 14
    assert np.allclose(
        best.transition_matrix.sum(axis=1) + best.absorption_probabilities,
        1.0,
    )
