"""Checks of the score, the expected error and the updated score."""
import random

import numpy as np
import pytest

from etcprecision import core
from tests.small_logs import random_setting

ENABLED = {(): {"A", "B"}}


def test_figure_1():
    assert core.precision([("A",)] * 1000, ENABLED) == 0.5
    assert core.precision([("A",)] * 999 + [("B",)], ENABLED) == 1


def test_example_with_two_common_activities():
    """Section 5.1: the local bound is 1/N."""
    log = [("A",)] * 5 + [("B",)] * 5
    bound = core.bounds(log, ENABLED, b=2, d_min=2, B=2)
    assert bound.G == 0
    assert bound.U[0] == pytest.approx(1 / len(log))


@pytest.mark.parametrize("score, scale, target", [
    (0.19, 0.03, 0.19), (0.18, 0.5, 0.14), (0.0, 0.1, 0.3), (1.0, 2.0, 0.7)])
def test_expected_error(score, scale, target):
    """Compare the exact values with numerical integration."""
    z = np.linspace(-40, 40, 4_000_001)
    density = 0.5 * np.exp(-np.abs(z))
    error = np.abs(np.clip(score + scale * z, 0, 1) - target)
    assert core.expected_error(score, scale, target) == pytest.approx(
        np.trapezoid(error * density, z), abs=1e-5)
    assert core.probability_of_error(score, scale, target) == pytest.approx(
        np.trapezoid((error > 0.05) * density, z), abs=1e-4)


def test_observed_replacements():
    """The updated scores equal a full calculation."""
    replacements = pytest.importorskip("experiments.replacements")
    rng = random.Random(1)
    for _ in range(200):
        domain, enabled, _, _ = random_setting(rng, all_allowed=True)
        log = rng.choices(domain, k=12)
        changes = replacements.observed_replacements(log, enabled)
        assert replacements.check_update(log, enabled, changes) < 1e-12
