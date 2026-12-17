"""The example of Figure 1, with its bounds and one private release.

The model allows either A or B as the only activity of a case. This example
needs no event log and no process mining library.

Usage: python example.py
"""
import numpy as np

from etcprecision import core

A, B = ("A",), ("B",)
ENABLED = {(): {"A", "B"}}      # both activities are enabled at the start
CONSTANTS = {"b": 2, "d_min": 2, "B": 2}


def main():
    before = [A] * 1000
    after = [A] * 999 + [B]
    print("Precision before the replacement:", core.precision(before, ENABLED))
    print("Precision after the replacement: ", core.precision(after, ENABLED))

    balanced = [A] * 500 + [B] * 500
    for text, log in [("1,000 x A", before),
                      ("500 x A and 500 x B", balanced)]:
        bound = core.bounds(log, ENABLED, **CONSTANTS)
        S = core.smooth_bound(bound.U, epsilon=1.0, delta=1e-6)
        score = core.precision(log, ENABLED)
        print(f"\nLog: {text}")
        print(f"  upper bound on global sensitivity: {bound.H:.4f}")
        print(f"  upper bound on local sensitivity:  {bound.U[0]:.4f}")
        print(f"  smooth bound (epsilon = 1):        {S:.4f}")
        print("  expected absolute error:          "
              f" {core.expected_error(score, 2 * S, score):.4f}")
        released = core.smooth_release(score, S, 1.0, np.random.default_rng())
        print(f"  one released score:                {released:.4f}")


if __name__ == "__main__":
    main()
