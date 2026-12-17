"""Random small settings and exact sensitivities by enumeration."""
import itertools
import math
import random

from etcprecision import core


def all_traces(labels, length):
    """Return all nonempty traces up to a length."""
    return [trace for k in range(1, length + 1)
            for trace in itertools.product(labels, repeat=k)]


def random_setting(rng, all_allowed=False):
    """Return a domain, enabled sets, the labels and the length limit.

    The label x is not part of the model. The enabled sets come from a random
    automaton or are chosen independently for each prefix.
    """
    model_labels = rng.choice(["ab", "abc"])
    labels = model_labels + "x"
    length = rng.choice([1, 2, 3] if len(model_labels) == 2 else [1, 2])
    states = rng.randint(1, 3)
    step = {(s, a): rng.randrange(states) for s in range(states)
            for a in model_labels if rng.random() < 0.6}
    automaton = rng.random() < 0.5
    enabled = {}
    for k in range(length + 1):
        for q in itertools.product(labels, repeat=k):
            if automaton:
                state = 0
                for a in q:
                    state = step.get((state, a)) if state is not None else None
                enabled[q] = frozenset(a for a in model_labels
                                       if (state, a) in step)
            else:
                enabled[q] = frozenset(a for a in model_labels
                                       if rng.random() < 0.5)
    if not enabled[()]:
        enabled[()] = frozenset(rng.choice(model_labels))
    domain = all_traces(labels, length)
    if not all_allowed:
        domain = rng.sample(domain, min(len(domain), rng.randint(2, 6)))
    return domain, enabled, model_labels, length


def smallest_branching_contribution(domain, enabled, count_endings=False):
    """Return b, or infinity if no allowed trace branches."""
    b = math.inf
    for trace in domain:
        for q in core.prefixes(trace, count_endings):
            next_step = trace[len(q)] if len(trace) > len(q) else None
            if any(other[:len(q)] == q and len(other) > len(q)
                   and other[len(q)] != next_step
                   and other[len(q)] in enabled[q] for other in domain):
                b = min(b, core.contribution(trace, enabled, count_endings))
                break
    return b


def neighbours(log, domain):
    """Return all logs that differ from ``log`` in one case."""
    return {tuple(sorted(log[:i] + log[i + 1:] + (trace,)))
            for i in range(len(log)) for trace in domain}


class Setting:
    """All logs of one size over a small domain, with exact sensitivities."""

    def __init__(self, domain, enabled, B, size, count_endings=False):
        contributions = [core.contribution(s, enabled, count_endings)
                         for s in domain]
        self.valid = min(contributions) > 0
        if not self.valid:
            return
        self.size, self.B = size, B
        self.d_min = min(contributions)
        self.b = smallest_branching_contribution(domain, enabled, count_endings)
        self.logs = list(itertools.combinations_with_replacement(
            sorted(domain), size))
        score = {log: core.precision(log, enabled, count_endings)
                 for log in self.logs}
        self.neighbours = {log: neighbours(log, domain) for log in self.logs}
        self.local = {log: max(abs(score[log] - score[other])
                               for other in self.neighbours[log])
                      for log in self.logs}
        self.bounds = {log: core.bounds(list(log), enabled, self.b, self.d_min,
                                        B, count_endings)
                       for log in self.logs}


def settings(seed, trials, count_endings=False, all_allowed=False):
    """Yield random small settings."""
    rng = random.Random(seed)
    for _ in range(trials):
        domain, enabled, model_labels, length = random_setting(rng, all_allowed)
        B = (length + (1 if count_endings else 0)) * len(model_labels)
        for size in (2, 3):
            if math.comb(len(domain) + size - 1, size) > 600:
                continue
            setting = Setting(domain, enabled, B, size, count_endings)
            if setting.valid:
                yield setting, enabled, domain
