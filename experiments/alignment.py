"""Checks of PM4Py's alignment-based precision on Sepsis (Section S7).

For both models and traces of at most 50 events, the script takes E(q) from the
markings where PM4Py's alignment search stops and applies Eq. 1. It compares
the result with PM4Py's alignment score, repeats 150 searches in reverse order,
changes the order of the cases, and compares E(q) with token replay.

Usage: python -m experiments.alignment [--output FOLDER]
"""
import argparse
import random
from pathlib import Path

from etcprecision import core, logs, replay
from experiments import common

from pm4py.algo.evaluation.precision.variants import align_etconformance

LENGTH = 50
QUIET = {"show_progress_bar": False}
search = getattr(align_etconformance, "__align_trace_stop_marking")


def alignment_enabled(prefix, net, initial, final):
    """Return E(q) and the number of optimal stopping markings.

    The first value is None if PM4Py excludes the prefix, because it cannot be
    matched with synchronous and silent moves alone.
    """
    trace = replay.to_event_log([prefix])[0]
    stops = search(trace, net, initial, final, parameters=QUIET)
    if stops is None:
        return None, 0
    stops = [{(p.name[0], p.name[1]): m[p] for p in m} for m in stops]
    markings = align_etconformance.transform_markings_from_sync_to_original_net(
        [stops], net, parameters=QUIET)[0]
    labels = frozenset().union(*(replay.enabled_labels(net, m)
                                 for m in markings))
    return labels, len(markings)


def alignment_precision(log, net, initial, final):
    return align_etconformance.apply(replay.to_event_log(log), net, initial,
                                     final, parameters=QUIET)


def main():
    parser = argparse.ArgumentParser(description="Alignment-based precision")
    parser.add_argument("--output", type=Path, default=common.ROOT / "output")
    args = parser.parse_args()
    training, evaluation = logs.load_halves("Sepsis")
    log = logs.shorten(evaluation, LENGTH)
    prefixes = logs.distinct_prefixes(log)
    shuffled = log[:]
    random.Random(7).shuffle(shuffled)

    rows = []
    for model in replay.NOISE_THRESHOLDS:
        net, initial, final = replay.discover(training, model)
        found = {q: alignment_enabled(q, net, initial, final) for q in prefixes}
        enabled = {q: labels or frozenset() for q, (labels, _) in found.items()}
        enabled[()] = replay.enabled_labels(net, initial)
        token = common.enabled_for(log, net, initial, final)
        sample = random.Random(1).sample(prefixes, 150)
        rows.append({
            "log": "Sepsis", "model": model, "ell": LENGTH,
            "P_alignment_pm4py": alignment_precision(log, net, initial, final),
            "P_alignment_eq1": core.precision(log, enabled),
            "P_token_pm4py": replay.pm4py_precision(log, net, initial,
                                                    final),
            "P_alignment_shuffled_cases": alignment_precision(
                shuffled, net, initial, final),
            "P_alignment_reversed_cases": alignment_precision(
                log[::-1], net, initial, final),
            "prefixes": len(prefixes),
            "prefixes_excluded": sum(x[0] is None for x in found.values()),
            "prefixes_with_several_stops": sum(x[1] > 1
                                               for x in found.values()),
            "repeated_searches": len(sample),
            "repeated_mismatches": sum(
                alignment_enabled(q, net, initial, final)[0] != found[q][0]
                for q in reversed(sample)),
            "prefixes_different_from_token": sum(enabled[q] != token[q]
                                                 for q in prefixes),
        })
    common.save(rows, args.output / "alignment" / "Sepsis.json")


if __name__ == "__main__":
    main()
