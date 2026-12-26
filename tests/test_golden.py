"""Pins the engine's numbers on a small plan, through its public interface.

The reference in golden.npz catches unintended changes. It says nothing about whether
the numbers are right: test_depthmapx.py does. Re-record it (python tests/test_golden.py)
only for a change that is meant to alter results.
"""
from pathlib import Path

import numpy as np
import pytest

from engine_input import analyse_plan

GOLDEN = Path(__file__).with_name("golden.npz")


@pytest.fixture(scope="module")
def results():
    return analyse_plan()


@pytest.mark.parametrize("name", sorted(np.load(GOLDEN).files) if GOLDEN.exists() else [])
def test_matches_reference(results, name):
    expected = np.load(GOLDEN)[name]
    if expected.dtype.kind in "iu":
        np.testing.assert_array_equal(results[name], expected)
    else:
        np.testing.assert_allclose(results[name], expected, rtol=1e-9)


def test_nothing_missing_or_extra(results):
    assert sorted(results) == sorted(np.load(GOLDEN).files)


if __name__ == "__main__":
    np.savez_compressed(GOLDEN, **analyse_plan())
    print(f"Wrote {GOLDEN}")
