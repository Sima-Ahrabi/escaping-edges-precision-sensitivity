"""Reading, splitting and shortening the four public event logs."""
import gzip
import os
import random
import xml.etree.ElementTree as ElementTree
from pathlib import Path

SPLIT_SEED = 2026

# File name, number of cases and number of events of each log.
LOGS = {
    "Sepsis": ("Sepsis Cases - Event Log.xes.gz", 1_050, 15_214),
    "Domestic": ("DomesticDeclarations.xes.gz", 10_500, 56_437),
    "Permit": ("PermitLog.xes.gz", 7_065, 86_581),
    "BPI2017": ("BPI Challenge 2017.xes.gz", 31_509, 1_202_267),
}


def data_directory():
    """Return the folder with the logs (variable LOG_DIR, default data/)."""
    default = Path(__file__).resolve().parents[1] / "data"
    return Path(os.environ.get("LOG_DIR", default))


def _name(element):
    for child in element:
        if child.get("key") == "concept:name":
            return child.get("value")
    raise ValueError("A trace or an event has no concept:name.")


def read_xes(path):
    """Return the case identifiers and the traces of a .xes.gz file.

    Only the attribute concept:name is read. Cases and events keep the order
    of the file.
    """
    case_ids, traces = [], []
    with gzip.open(path, "rb") as file:
        for _, element in ElementTree.iterparse(file):
            if element.tag.rsplit("}", 1)[-1] != "trace":
                continue
            events = [child for child in element
                      if child.tag.rsplit("}", 1)[-1] == "event"]
            case_ids.append(_name(element))
            traces.append(tuple(_name(event) for event in events))
            element.clear()
    return case_ids, traces


def load(name):
    """Return the case identifiers and the traces of one of the four logs."""
    file_name, cases, events = LOGS[name]
    case_ids, traces = read_xes(data_directory() / file_name)
    found = (len(traces), sum(len(trace) for trace in traces))
    if found != (cases, events):
        raise ValueError(f"{file_name}: expected {cases} cases and {events} "
                         f"events, found {found[0]} and {found[1]}.")
    return case_ids, traces


def split_positions(size):
    """Return the shuffled positions of the training and evaluation halves."""
    order = list(range(size))
    random.Random(SPLIT_SEED).shuffle(order)
    return order[:size // 2], order[size // 2:]


def load_halves(name):
    """Return the training and the evaluation traces of a log."""
    _, traces = load(name)
    training, evaluation = split_positions(len(traces))
    return [traces[i] for i in training], [traces[i] for i in evaluation]


def shorten(log, length):
    """Keep the first ``length`` events of every trace."""
    return [trace[:length] for trace in log]


def distinct_prefixes(log):
    """Return the distinct nonempty proper prefixes in order of appearance."""
    return list(dict.fromkeys(trace[:i] for trace in log
                              for i in range(1, len(trace))))
