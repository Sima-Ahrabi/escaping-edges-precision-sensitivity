"""Comparison with a noisy prefix tree (Table 2, Table S9, Section S6).

The tree is adapted from Chen, Fung and Desai (2011, arXiv:1112.2020). Each of
the ell levels gets the budget epsilon / ell. One replacement changes the
counts of a level by at most two in total, so each count receives Laplace noise
with scale 2 ell / epsilon. A child is kept if its noisy count is at least two
standard deviations of the noise. Children with a true count of zero are drawn
together from a binomial distribution. All labels outside the model share one
extra symbol. The adjustment for consistency across levels is omitted.

An attempt fails if the tree exceeds 20,000 nodes. It then returns 0.5. The
fixed seed makes the simulation repeatable. A private release needs fresh,
private randomness.

Usage: python -m experiments.prefix_tree LOG [--output FOLDER]
"""
import math
from collections import Counter, defaultdict

import numpy as np

from etcprecision import core, logs, replay
from experiments import common

ATTEMPTS = 20
MAX_NODES = 20_000
FALLBACK = 0.5
OTHER = "__OTHER__"
SEED = 2026


class EnabledSets:
    """E(q) for prefixes that appear only during the simulation."""

    def __init__(self, net, initial, final):
        self.model = (net, initial, final)
        self.known = {(): replay.enabled_labels(net, initial)}

    def add(self, prefixes):
        new = [q for q in prefixes if q not in self.known]
        self.known.update(replay.enabled_sets(new, *self.model,
                                              batch_size=20_000))


def tree_score(weights, children, enabled):
    """Return precision from the weights and the children of kept nodes."""
    kept = [q for q in weights if q == () or weights[q] > 0]
    enabled.add(kept)
    numerator = sum(weights[q] * len(children[q] & enabled.known[q])
                    for q in kept)
    denominator = sum(weights[q] * len(enabled.known[q]) for q in kept)
    return numerator / denominator if denominator > 0 else 0.0


def grow_tree(size, counts, next_labels, symbols, length, scale, rng):
    """Return node weights, children and node count of one noisy tree."""
    threshold = 2 * math.sqrt(2) * scale
    p_zero = 0.5 * math.exp(-threshold / scale)
    weights, children = Counter({(): size}), defaultdict(set)
    level, nodes = {(): size}, 1
    for _ in range(length):
        following = {}
        for q in level:
            observed = sorted(next_labels.get(q, ()))
            for a in observed:
                noisy = counts[q + (a,)] + rng.laplace(0, scale)
                if noisy >= threshold:
                    following[q + (a,)] = noisy
            kept = rng.binomial(len(symbols) - len(observed), p_zero)
            if kept:
                empty = [a for a in symbols if a not in set(observed)]
                for a in rng.choice(empty, size=kept, replace=False):
                    noisy = threshold + rng.exponential(scale)
                    following[q + (str(a),)] = noisy
        for child, noisy in following.items():
            parent = child[:-1]
            children[parent].add(child[-1])
            if parent != ():
                weights[parent] += noisy
        nodes += len(following)
        level = following
        if nodes > MAX_NODES or not level:
            break
    return weights, children, nodes


def summary(attempts, P_full):
    """Return error estimates over completed and over all attempts."""
    every = [abs(FALLBACK - P_full) if x["failed"] else x["error"]
             for x in attempts]
    completed = [x for x in attempts if not x["failed"]]
    result = {
        "failures": len(attempts) - len(completed),
        "error_with_fallback": float(np.mean(every)),
        "error_with_fallback_se": float(np.std(every, ddof=1)
                                        / math.sqrt(len(every))),
    }
    if completed:
        scores = np.array([x["score"] for x in completed])
        errors = np.abs(scores - P_full)
        several = len(completed) > 1
        result.update({
            "mean_score": float(scores.mean()),
            "sd_score": float(scores.std(ddof=1)) if several else None,
            "error": float(errors.mean()),
            "error_se": (float(errors.std(ddof=1) / math.sqrt(len(errors)))
                         if several else None),
            "error_mapped": float(np.mean([x["error_mapped"]
                                           for x in completed])),
            "mean_nodes": float(np.mean([x["nodes"] for x in completed])),
        })
    return result


def main():
    args = common.arguments("Noisy prefix tree")
    training, evaluation = logs.load_halves(args.log)
    net, initial, final = replay.discover(training, "IM")
    P_full = core.precision(
        evaluation, common.enabled_for(evaluation, net, initial, final))
    labels = replay.model_labels(net)
    symbols = sorted(labels) + [OTHER]
    enabled = EnabledSets(net, initial, final)

    rows = []
    for length in common.LENGTHS:
        mapped = [tuple(a if a in labels else OTHER for a in trace)
                  for trace in logs.shorten(evaluation, length)]
        n, counts = core.count_prefixes(mapped)
        next_labels = defaultdict(set)
        for qa in counts:
            next_labels[qa[:-1]].add(qa[-1])
        P_mapped = tree_score(n, next_labels, enabled)

        for epsilon in common.EPSILONS:
            scale = 2 * length / epsilon
            rng = np.random.default_rng(SEED)
            attempts = []
            for _ in range(ATTEMPTS):
                weights, children, nodes = grow_tree(
                    len(mapped), counts, next_labels, symbols, length, scale,
                    rng)
                attempt = {"failed": nodes > MAX_NODES, "nodes": nodes}
                if not attempt["failed"]:
                    score = tree_score(weights, children, enabled)
                    attempt.update(score=score, error=abs(score - P_full),
                                   error_mapped=abs(score - P_mapped))
                attempts.append(attempt)
            rows.append({"log": args.log, "model": "IM", "ell": length,
                         "epsilon": epsilon, "N": len(mapped),
                         "symbols": len(symbols), "scale": scale,
                         "P_full": P_full, "P_mapped": P_mapped,
                         **summary(attempts, P_full), "attempts": attempts})
            print(args.log, length, epsilon, "failures:", rows[-1]["failures"])
    common.save(rows, args.output / "prefix_tree" / f"{args.log}.json")


if __name__ == "__main__":
    main()
