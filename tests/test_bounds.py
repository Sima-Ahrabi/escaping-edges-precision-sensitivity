"""Checks of the theorems on small logs. They support the proofs but do not
replace them.

Every test enumerates all logs of two or three cases and all their neighbours.
"""
import random

import numpy as np
import pytest

from etcprecision import core
from tests.small_logs import random_setting, settings

SLACK = 1e-12
WEIGHTS = pytest.mark.parametrize("count_endings", [False, True],
                                  ids=["continuing cases", "with endings"])


@WEIGHTS
def test_global_sensitivity(count_endings):
    """Theorem 1."""
    for s, _, _ in settings(1, 300, count_endings):
        exact = max(s.local.values())
        lower = max(0.0, (1 - s.B / s.size) / s.b)
        assert lower - SLACK <= exact
        assert exact <= core.global_bound(s.size, s.b, s.d_min, s.B) + SLACK


def test_all_traces_allowed():
    """Corollary 2."""
    for s, enabled, _ in settings(2, 150, all_allowed=True):
        k_0 = len(enabled[()])
        assert s.b == s.d_min == k_0
        exact = max(s.local.values())
        assert 1 / k_0 - SLACK <= exact
        assert exact <= min(1, (1 + s.B / s.size) / k_0) + SLACK


@WEIGHTS
def test_local_sensitivity(count_endings):
    """Theorem 3."""
    for s, _, _ in settings(3, 300, count_endings):
        for log in s.logs:
            bound = s.bounds[log]
            assert s.local[log] <= min(1, (bound.G + s.B) / bound.D) + SLACK


@WEIGHTS
def test_distance_bounds(count_endings):
    """Lemma 4 at distance one, and U_N = H_N."""
    for s, _, _ in settings(4, 300, count_endings):
        for log in s.logs:
            bound = s.bounds[log]
            assert bound.U[s.size] == pytest.approx(bound.H, abs=SLACK)
            assert np.all(bound.U <= bound.U_simple + SLACK)
            for other in s.neighbours[log]:
                assert s.local[other] <= bound.U[1] + SLACK


@WEIGHTS
def test_smoothness(count_endings):
    """Theorem 5."""
    epsilon, delta = 1.0, 1e-6
    factor = np.exp(epsilon / (2 * np.log(2 / delta)))
    for s, _, _ in settings(5, 200, count_endings):
        smooth = {log: core.smooth_bound(s.bounds[log].U, epsilon, delta)
                  for log in s.logs}
        for log in s.logs:
            assert smooth[log] >= s.local[log] - SLACK
            for other in s.neighbours[log]:
                assert np.all(s.bounds[log].U[:-1]
                              <= s.bounds[other].U[1:] + SLACK)
                assert smooth[log] <= factor * smooth[other] + SLACK


def test_repeated_log():
    """Corollary 6, local sensitivity after every case is repeated r times."""
    rng = random.Random(6)
    for _ in range(200):
        domain, enabled, model_labels, length = random_setting(rng, True)
        log = [rng.choice(domain) for _ in range(rng.randint(1, 3))]
        B = length * len(model_labels)
        n, c = core.count_prefixes(log)
        D = core.weighted_counts(n, c, enabled)[1]
        G_abs = max((n[q] for q in n for a in enabled[q]
                     if c[q + (a,)] == 0), default=0)
        for r in (2, 3, 5):
            repeated = log * r
            score = core.precision(repeated, enabled)
            local = 0.0
            for old in set(repeated):
                rest = repeated[:]
                rest.remove(old)
                for new in domain:
                    changed = core.precision(rest + [new], enabled)
                    local = max(local, abs(changed - score))
            assert abs(local - G_abs / D) <= B / (r * D) + SLACK


def test_two_weights_differ():
    """The example of Section S10."""
    enabled = {(): {"A"}, ("A",): {"B"}, ("A", "B"): set()}
    before = [("A",)] * 10
    after = [("A",)] * 9 + [("A", "B")]
    assert core.precision(before, enabled) == 1
    assert core.precision(after, enabled) == 1
    assert core.precision(before, enabled, count_endings=True) == 0.5
    assert core.precision(after, enabled, count_endings=True) == 1
