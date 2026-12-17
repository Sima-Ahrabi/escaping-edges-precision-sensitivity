"""Escaping-edges precision and bounds on the effect of replacing one case.

A trace is a tuple of activity labels and a log is a list of traces. The
argument ``enabled`` maps a prefix q to the set E(q) of activities that the
model enables after q. Names follow the notation of the paper.

By default, the weight of a prefix is the number of cases that continue beyond
it. With ``count_endings=True``, cases that end at the prefix count as well
(Section S10 of the supplement).
"""
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np


def prefixes(trace, count_endings=False):
    """Return the prefixes of a trace that carry weight."""
    return [trace[:i] for i in range(len(trace) + (1 if count_endings else 0))]


def count_prefixes(log, count_endings=False):
    """Return the counters n and c.

    n[q] is the weight of prefix q, and c[q + (a,)] is the number of cases
    that begin with q followed by a.
    """
    n, c = Counter(), Counter()
    for trace in log:
        for q in prefixes(trace, count_endings):
            n[q] += 1
        for i in range(1, len(trace) + 1):
            c[trace[:i]] += 1
    return n, c


def weighted_counts(n, c, enabled):
    """Return the numerator O and the denominator D of precision (Eq. 1)."""
    numerator = denominator = 0
    for q, weight in n.items():
        numerator += weight * sum(1 for a in enabled[q] if c[q + (a,)] > 0)
        denominator += weight * len(enabled[q])
    return numerator, denominator


def precision(log, enabled, count_endings=False):
    """Return escaping-edges precision P(L) = O(L) / D(L)."""
    n, c = count_prefixes(log, count_endings)
    numerator, denominator = weighted_counts(n, c, enabled)
    return numerator / denominator


def contribution(trace, enabled, count_endings=False):
    """Return the denominator contribution d of one trace (Eq. 2)."""
    return sum(len(enabled[q]) for q in prefixes(trace, count_endings))


def global_bound(size, b, d_min, B):
    """Return H_N, the upper bound on global sensitivity (Theorem 1).

    Use ``b=math.inf`` if no allowed trace branches.
    """
    return min(1.0, 1.0 / b + B / (size * d_min))


@dataclass
class Bounds:
    """Bounds for one log. U[t] holds for all logs within t replacements."""

    G: int                  # Eq. 10
    D: int                  # denominator of precision
    H: float                # H_N, Theorem 1
    U: np.ndarray           # U_0, ..., U_N, Eq. 15
    U_simple: np.ndarray    # the same bound with N in place of G_t


def bounds(log, enabled, b, d_min, B, count_endings=False):
    """Return the bounds of Section 5 for distances t = 0, ..., N."""
    size = len(log)
    n, c = count_prefixes(log, count_endings)
    _, D = weighted_counts(n, c, enabled)
    H = global_bound(size, b, d_min, B)
    t = np.arange(size + 1)

    # Upper bound on G after t replacements (Eq. 13).
    pairs = sorted(((c[q + (a,)], n[q]) for q in n for a in enabled[q]),
                   key=lambda pair: pair[0])
    next_counts = np.array([pair[0] for pair in pairs])
    largest_weight = np.maximum.accumulate(
        np.array([pair[1] for pair in pairs], dtype=float))
    last = np.searchsorted(next_counts, t + 1, side="right") - 1
    reachable = np.where(last >= 0, largest_weight[np.maximum(last, 0)] + t,
                         -np.inf)
    G_t = np.minimum(size, np.maximum(t, reachable))

    # Lower bound on D after t replacements (Eq. 14).
    d = np.array(sorted((contribution(s, enabled, count_endings) for s in log),
                        reverse=True), dtype=float)
    removed = np.concatenate([[0.0], np.cumsum(d)])
    D_t = D - removed[t] + t * d_min

    G = max((n[q] for q in n for a in enabled[q] if c[q + (a,)] <= 1),
            default=0)
    return Bounds(G=G, D=D, H=H,
                  U=np.minimum(H, (G_t + B) / D_t),
                  U_simple=np.minimum(H, (size + B) / D_t))


def smooth_bound(U, epsilon, delta):
    """Return the smooth upper bound S_beta (Eq. 16) with beta from Eq. 18."""
    beta = epsilon / (2 * math.log(2 / delta))
    return float(np.max(np.exp(-beta * np.arange(len(U))) * U))


def expected_error(score, scale, target):
    """Return E|X - target| for X = clip(score + scale * Z, 0, 1).

    Z is a standard Laplace variable. The value is exact (Eq. S3).
    """
    def integral(x):
        if x < score:
            return 0.5 * scale * math.exp((x - score) / scale)
        return x - score + 0.5 * scale * math.exp(-(x - score) / scale)
    return 2 * integral(target) - integral(0.0) - integral(1.0) + 1.0 - target


def probability_of_error(score, scale, target, tolerance=0.05):
    """Return the probability that |X - target| exceeds the tolerance."""
    def cdf(x):
        if x < score:
            return 0.5 * math.exp((x - score) / scale)
        return 1 - 0.5 * math.exp(-(x - score) / scale)
    low, high = target - tolerance, target + tolerance
    return (cdf(low) if low > 0 else 0.0) + (1 - cdf(high) if high < 1 else 0.0)


def smooth_release(score, S, epsilon, rng):
    """Return one clipped score with Laplace noise of scale 2 S / epsilon.

    This function illustrates Eq. 18. A release of confidential data also needs
    a noise generator that is safe in floating-point arithmetic.
    """
    return float(np.clip(score + 2 * S / epsilon * rng.laplace(), 0.0, 1.0))
