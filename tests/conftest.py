"""Shared fixtures for the SSM-CGM-Stream demo tests.

The forecasting architecture is SSM-CGM-Stream by Shakson Isaac (Isaac, Collin
and Patel, arXiv:2510.04386). All test inputs are synthetic.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from demo.app import app
    with TestClient(app) as c:      # "with" runs the startup hook that loads the model
        yield c


@pytest.fixture(scope="session")
def examples():
    return json.loads((ROOT / "demo" / "examples.json").read_text())["examples"]


@pytest.fixture
def request_body(examples):
    """A valid request built from the post-meal example (a fresh copy per test)."""
    e = next(x for x in examples if x["id"] == "post_meal")
    return copy.deepcopy({k: e[k] for k in ("start", "interval_minutes", "glucose_mgdl", "profile")})
