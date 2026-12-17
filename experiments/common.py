"""Settings and helper functions shared by the experiments."""
import argparse
import json
from pathlib import Path

from etcprecision import core, logs, replay

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = [20, 50]
EPSILONS = [0.1, 0.5, 1.0]
DELTA = 1e-6
TOLERANCE = 0.05


def arguments(description, models=False):
    """Read the log name, the output folder and, if needed, the model."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("log", choices=list(logs.LOGS))
    if models:
        parser.add_argument("--model", choices=list(replay.NOISE_THRESHOLDS),
                            help="run one model only (default: both)")
    parser.add_argument("--output", type=Path, default=ROOT / "output",
                        help="output folder (default: output/)")
    return parser.parse_args()


def save(data, path):
    """Write a JSON file and create its folder if necessary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print("written:", path)


def public_constants(size, net, initial, length):
    """Return k_0, B and H_N for the domain of all traces up to the limit."""
    k_0 = len(replay.enabled_labels(net, initial))
    B = length * len(replay.model_labels(net))
    return k_0, B, core.global_bound(size, k_0, k_0, B)


def enabled_for(log, net, initial, final):
    """Return E(q) for the empty prefix and all proper prefixes of a log."""
    enabled = replay.enabled_sets(logs.distinct_prefixes(log), net, initial,
                                  final)
    enabled[()] = replay.enabled_labels(net, initial)
    return enabled
