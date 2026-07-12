from __future__ import annotations

import numpy as np
import pytest

from b_problem.problem_3 import (
    MultiStagePolicy,
    all_policy_matrix,
    enumerate_multistage_policies,
    evaluate_multistage_policy,
    optimize_by_tree_dp,
    vectorized_policy_costs,
)
from b_problem.data import multistage_spec


def test_tree_dp_equals_full_enumeration(config) -> None:
    spec = multistage_spec(config)
    dp_best, sizes = optimize_by_tree_dp(spec)
    frame, enum_best = enumerate_multistage_policies(spec)
    assert dp_best.policy.code == "11111111|111|111|0|1"
    assert enum_best.policy == dp_best.policy
    assert enum_best.expected_cost == pytest.approx(1258 / 9, abs=1e-10)
    assert enum_best.expected_profit == pytest.approx(542 / 9, abs=1e-10)
    assert int(frame["proper"].sum()) == 17060
    assert sizes == {"S1": 5, "S2": 5, "S3": 4, "root_candidates": 202}


def test_vectorized_and_recursive_evaluators_match(config) -> None:
    spec = multistage_spec(config)
    all_bits = all_policy_matrix()
    selected = all_bits[[0, 1234, 32768, 65535, 65533]]
    costs, proper = vectorized_policy_costs(spec, selected)
    for index, bits in enumerate(selected):
        evaluation = evaluate_multistage_policy(spec, MultiStagePolicy.from_iterable(bits))
        assert evaluation.proper == bool(proper[index])
        if evaluation.proper:
            assert evaluation.expected_cost == pytest.approx(costs[index], abs=1e-10)
