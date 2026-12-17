"""Exact scores, sensitivity bounds and expected errors (Tables 1, S3-S7).

For each model and length limit, the script computes precision of the full and
the shortened evaluation traces, the bounds of Section 5, and the exact
expected error of the smooth and the global release. It also compares the
scores with PM4Py and checks that the order of replay does not matter.

Usage: python -m experiments.accuracy LOG [--model MODEL] [--output FOLDER]
"""
import random

import pm4py

from etcprecision import core, logs, replay
from experiments import common


def check_replay_order(prefixes, enabled, net, initial, final):
    """Replay prefixes in another order, in other batches, and one by one."""
    rng = random.Random(7)
    sample = (prefixes[:] if len(prefixes) <= 60_000
              else rng.sample(prefixes, 10_000))
    rng.shuffle(sample)
    again = replay.enabled_sets(sample, net, initial, final, batch_size=7_000)
    single = rng.sample(prefixes, min(200, len(prefixes)))
    return {
        "distinct_prefixes": len(prefixes),
        "shuffled_checked": len(sample),
        "shuffled_mismatches": sum(again[q] != enabled[q] for q in sample),
        "single_checked": len(single),
        "single_mismatches": sum(
            replay.enabled_sets([q], net, initial, final)[q] != enabled[q]
            for q in single),
    }


def evaluate(log, enabled, net, initial, final, length, P_full):
    """Return scores, bounds and expected errors for one length limit."""
    short = logs.shorten(log, length)
    size = len(short)
    P_ell = core.precision(short, enabled)
    k_0, B, H_N = common.public_constants(size, net, initial, length)
    bound = core.bounds(short, enabled, b=k_0, d_min=k_0, B=B)
    row = {
        "ell": length, "N": size, "A_M": len(replay.model_labels(net)),
        "k_0": k_0, "B": B, "P_full": P_full, "P_ell": P_ell,
        "P_ell_pm4py": replay.pm4py_precision(short, net, initial, final),
        "difference": abs(P_ell - P_full),
        "G": bound.G, "D": bound.D, "D_per_case": bound.D / size,
        "U_0": float(bound.U[0]), "H_N": H_N, "GS_lower": 1.0 / k_0,
        "distinct_prefixes": len(logs.distinct_prefixes(short)),
        "epsilon": {},
    }
    for epsilon in common.EPSILONS:
        S = core.smooth_bound(bound.U, epsilon, common.DELTA)
        S_simple = core.smooth_bound(bound.U_simple, epsilon, common.DELTA)
        result = {"S": S, "S_simple": S_simple, "scale_ratio": S_simple / S}
        for kind, scale in [("smooth", 2 * S / epsilon),
                            ("global", H_N / epsilon)]:
            result[kind] = {
                "noise_error": core.expected_error(P_ell, scale, P_ell),
                "total_error": core.expected_error(P_ell, scale, P_full),
                "probability_above_0.05": core.probability_of_error(
                    P_ell, scale, P_full, common.TOLERANCE),
            }
        row["epsilon"][str(epsilon)] = result
    return row


def main():
    args = common.arguments("Accuracy of the private scores", models=True)
    training, evaluation = logs.load_halves(args.log)
    models = [args.model] if args.model else list(replay.NOISE_THRESHOLDS)
    for model in models:
        net, initial, final = replay.discover(training, model)
        (args.output / "models").mkdir(parents=True, exist_ok=True)
        pm4py.write_pnml(net, initial, final, str(
            args.output / "models" / f"{args.log}_{model}.pnml"))

        enabled = common.enabled_for(evaluation, net, initial, final)
        order = {"log": args.log, "model": model, **check_replay_order(
            logs.distinct_prefixes(evaluation), enabled, net, initial, final)}
        common.save(order, args.output / "replay_order"
                    / f"{args.log}_{model}.json")

        P_full = core.precision(evaluation, enabled)
        P_full_pm4py = replay.pm4py_precision(evaluation, net, initial, final)
        rows = [{"log": args.log, "model": model, "P_full_pm4py": P_full_pm4py,
                 **evaluate(evaluation, enabled, net, initial, final, length,
                            P_full)}
                for length in common.LENGTHS]
        common.save(rows, args.output / "accuracy" / f"{args.log}_{model}.json")


if __name__ == "__main__":
    main()
