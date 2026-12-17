"""Two ways to replace one case (Tables S5, S6 and S8).

Constructed: replace a copy of the most common shortened trace with the prefix
that attains G(L), followed by an enabled activity that the log never shows
there. Observed (IM, 50 events): replace one copy of each distinct shortened
trace, in turn, with the most common shortened trace. Every change is a lower
bound on local sensitivity.

With --check, the script also calculates every observed replacement in full.

Usage: python -m experiments.replacements LOG [--check] [--output FOLDER]
"""
import sys
from collections import Counter

from etcprecision import core, logs, replay
from experiments import common

THRESHOLD = 0.001


def most_common_trace(log):
    return Counter(log).most_common(1)[0][0]


def replace(log, old, new):
    """Return the log after one copy of ``old`` is replaced with ``new``."""
    position = log.index(old)
    return log[:position] + log[position + 1:] + [new]


def constructed_replacement(log, enabled):
    """Return the removed trace and the added trace."""
    n, c = core.count_prefixes(log)
    common_trace = most_common_trace(log)
    G = max(n[q] for q in n for a in enabled[q] if c[q + (a,)] <= 1)
    at_most_once = [(q, a) for q in n if n[q] == G for a in sorted(enabled[q])
                    if c[q + (a,)] <= 1]
    for q, a in at_most_once:
        if c[q + (a,)] == 0:
            return common_trace, q + (a,)
    q, a = at_most_once[0]
    only_case = next(s for s in log if s[:len(q) + 1] == q + (a,))
    return only_case, common_trace


def observed_replacements(log, enabled):
    """Return the absolute change for each distinct trace of the log.

    Only the prefixes of the removed trace and of the most common trace change
    their counts, so the score is updated at these prefixes.
    """
    n, c = core.count_prefixes(log)
    numerator, denominator = core.weighted_counts(n, c, enabled)
    new = most_common_trace(log)

    def part(q, weight, counts_change):
        """Contribution of q to numerator and denominator after the change."""
        observed = sum(1 for a in enabled[q]
                       if c[q + (a,)] + counts_change.get(q + (a,), 0) > 0)
        return weight * observed, weight * len(enabled[q])

    changes = {}
    for old in dict.fromkeys(log):
        if old == new:
            changes[old] = 0.0
            continue
        weight_change, count_change = Counter(), Counter()
        for trace, sign in [(old, -1), (new, 1)]:
            for i in range(len(trace)):
                weight_change[trace[:i]] += sign
                count_change[trace[:i + 1]] += sign
        O, D = numerator, denominator
        for q, change in weight_change.items():
            before = part(q, n[q], {})
            after = part(q, n[q] + change, count_change)
            O += after[0] - before[0]
            D += after[1] - before[1]
        changes[old] = abs(O / D - numerator / denominator)
    return changes


def check_update(log, enabled, changes):
    """Compare the updated scores with a full calculation."""
    P, new = core.precision(log, enabled), most_common_trace(log)
    return max(abs(abs(core.precision(replace(log, old, new), enabled) - P)
                   - change) for old, change in changes.items())


def main():
    check = "--check" in sys.argv
    if check:
        sys.argv.remove("--check")
    args = common.arguments("Effect of single replacements")
    training, evaluation = logs.load_halves(args.log)

    rows = []
    for model in replay.NOISE_THRESHOLDS:
        net, initial, final = replay.discover(training, model)
        for length in common.LENGTHS:
            log = logs.shorten(evaluation, length)
            enabled = common.enabled_for(log, net, initial, final)
            k_0, B, _ = common.public_constants(len(log), net, initial, length)
            U_0 = float(core.bounds(log, enabled, b=k_0, d_min=k_0, B=B).U[0])
            old, new = constructed_replacement(log, enabled)
            P = core.precision(log, enabled)
            changed = core.precision(replace(log, old, new), enabled)
            rows.append({"log": args.log, "model": model, "ell": length,
                         "N": len(log), "added_trace_length": len(new),
                         "P": P, "P_after": changed,
                         "change": abs(changed - P), "U_0": U_0})

            if model == "IM" and length == 50:
                changes = observed_replacements(log, enabled)
                copies = Counter(log)
                observed = {
                    "log": args.log, "model": model, "ell": length,
                    "N": len(log), "distinct_traces": len(changes),
                    "largest_change": max(changes.values()),
                    "cases_at_least_0.001": sum(
                        copies[s] for s, x in changes.items()
                        if x >= THRESHOLD)}
                if check:
                    print("largest difference from a full calculation:",
                          check_update(log, enabled, changes))
    common.save(rows, args.output / "constructed_replacements"
                / f"{args.log}.json")
    common.save(observed, args.output / "observed_replacements"
                / f"{args.log}.json")


if __name__ == "__main__":
    main()
