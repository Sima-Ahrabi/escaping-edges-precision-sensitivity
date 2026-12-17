"""Why the trace length needs a limit (Section S7).

The model allows A, then B or C, then D. The log has 100 copies of <A, B, D>
and 100 copies of <A, C, D>. One copy of <A, B, D> is replaced with k
repetitions of an unknown label. Token replay skips this label, so precision
tends to zero as k grows.

Usage: python -m experiments.length_limit [--output FOLDER]
"""
import argparse
from pathlib import Path

from experiments import common
from etcprecision import replay

import pm4py
from pm4py.algo.evaluation.precision.variants import align_etconformance
from pm4py.objects.process_tree.utils.generic import parse


def main():
    parser = argparse.ArgumentParser(description="Effect of a long trace")
    parser.add_argument("--output", type=Path, default=common.ROOT / "output")
    args = parser.parse_args()
    net = pm4py.convert_to_petri_net(parse("->('A', X('B', 'C'), 'D')"))
    log = [("A", "B", "D")] * 100 + [("A", "C", "D")] * 100
    rows = []
    for k in (10, 100, 400):
        changed = log[1:] + [("X",) * k]
        rows.append({
            "k": k, "formula": 797 / (797 + k - 1),
            "token": replay.pm4py_precision(changed, *net),
            "alignment": align_etconformance.apply(
                replay.to_event_log(changed), *net,
                parameters={"show_progress_bar": False})})
        print(rows[-1])
    common.save(rows, args.output / "length_limit" / "example.json")


if __name__ == "__main__":
    main()
