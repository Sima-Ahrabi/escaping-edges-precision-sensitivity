"""Running times of replay and of the bound (Tables S5 and S6).

Replay time includes counting the prefixes of the shortened traces. Bound time
covers the trace contributions, sorting and U_t for all distances t.

Usage: python -m experiments.timing LOG [--output FOLDER]
"""
import time

from etcprecision import core, logs, replay
from experiments import common


def main():
    args = common.arguments("Running times")
    training, evaluation = logs.load_halves(args.log)
    rows = []
    for model in replay.NOISE_THRESHOLDS:
        net, initial, final = replay.discover(training, model)
        for length in common.LENGTHS:
            log = logs.shorten(evaluation, length)
            k_0, B, _ = common.public_constants(len(log), net, initial, length)
            start = time.perf_counter()
            enabled = common.enabled_for(log, net, initial, final)
            middle = time.perf_counter()
            core.bounds(log, enabled, b=k_0, d_min=k_0, B=B)
            end = time.perf_counter()
            rows.append({"log": args.log, "model": model, "ell": length,
                         "replay_seconds": round(middle - start, 1),
                         "bound_seconds": round(end - middle, 3)})
    common.save(rows, args.output / "timing" / f"{args.log}.json")


if __name__ == "__main__":
    main()
