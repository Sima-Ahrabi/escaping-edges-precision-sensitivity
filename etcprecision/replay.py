"""Process discovery and token replay with PM4Py 2.2.31."""
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["TQDM_DISABLE"] = "1"

import pm4py
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
from pm4py.algo.conformance.tokenreplay.variants.token_replay import Parameters
from pm4py.objects.log.obj import Event, EventLog, Trace
from pm4py.objects.petri_net.utils import align_utils

NOISE_THRESHOLDS = {"IM": 0.0, "IMf": 0.2}

# The settings of PM4Py's token-based precision.
REPLAY_SETTINGS = {
    Parameters.SHOW_PROGRESS_BAR: False,
    Parameters.CONSIDER_REMAINING_IN_FITNESS: False,
    Parameters.TRY_TO_REACH_FINAL_MARKING_THROUGH_HIDDEN: False,
    Parameters.STOP_IMMEDIATELY_UNFIT: True,
    Parameters.WALK_THROUGH_HIDDEN_TRANS: True,
    Parameters.CLEANING_TOKEN_FLOOD: False,
}


def to_event_log(traces):
    """Convert tuples of labels to a PM4Py event log."""
    return EventLog([Trace([Event({"concept:name": a}) for a in trace])
                     for trace in traces])


def discover(training_log, model):
    """Discover a Petri net with the Inductive Miner ("IM" or "IMf")."""
    tree = pm4py.discover_process_tree_inductive(
        to_event_log(training_log), noise_threshold=NOISE_THRESHOLDS[model])
    return pm4py.convert_to_petri_net(tree)


def model_labels(net):
    """Return the set A_M of visible labels. Each label must be unique."""
    labels = [t.label for t in net.transitions if t.label is not None]
    if len(labels) != len(set(labels)):
        raise ValueError("The model has duplicate visible labels.")
    return set(labels)


def enabled_labels(net, marking):
    """Return the labels enabled directly or through silent transitions."""
    reachable = (
        align_utils.get_visible_transitions_eventually_enabled_by_marking(
            net, marking))
    return frozenset(t.label for t in reachable if t.label is not None)


def enabled_sets(prefixes, net, initial, final, batch_size=10_000):
    """Return E(q) for nonempty prefixes. Unfit prefixes get the empty set."""
    enabled = {}
    for start in range(0, len(prefixes), batch_size):
        batch = prefixes[start:start + batch_size]
        results = token_replay.apply(
            to_event_log(batch), net, initial, final,
            variant=token_replay.Variants.TOKEN_REPLAY,
            parameters=REPLAY_SETTINGS)
        for q, result in zip(batch, results):
            labels = (t.label for t in result["enabled_transitions_in_marking"])
            enabled[q] = (frozenset(a for a in labels if a is not None)
                          if result["trace_is_fit"] else frozenset())
    return enabled


def pm4py_precision(log, net, initial, final):
    """Return PM4Py's own token-based precision, for comparison."""
    return pm4py.precision_token_based_replay(to_event_log(log), net, initial,
                                              final)
