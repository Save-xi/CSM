from __future__ import annotations

from pathlib import Path

import pytest

from b_problem.data import load_problem_config


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config(project_root: Path):
    return load_problem_config(project_root / "config" / "problem.yaml")
