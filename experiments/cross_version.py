"""Checks with a second PM4Py version (Section S7).

Run this script in an environment with PM4Py 2.7.23.16. It calculates the
alignment-based and the token-based precision of the saved Sepsis models, and
the score of a small log with a comma inside an activity label. The correct
score of the small log is 2/3.

Usage: python -m experiments.cross_version [--output FOLDER]
"""
import argparse
import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TQDM_DISABLE"] = "1"

import pm4py
from pm4py.algo.evaluation.precision.variants import (align_etconformance,
                                                      etconformance_token)
from pm4py.objects.log.obj import Event, EventLog, Trace
from pm4py.objects.process_tree.utils.generic import parse

from etcprecision import logs

ROOT = Path(__file__).resolve().parents[1]


def to_event_log(traces):
    return EventLog([
        Trace([Event({"concept:name": a, "time:timestamp": None})
               for a in trace], attributes={"concept:name": str(i)})
        for i, trace in enumerate(traces)])


def scores(traces, net, initial, final):
    log, quiet = to_event_log(traces), {"show_progress_bar": False}
    return {
        "alignment": align_etconformance.apply(log, net, initial, final,
                                               parameters=quiet),
        "token": etconformance_token.apply(log, net, initial, final,
                                           parameters=quiet)}


def main():
    parser = argparse.ArgumentParser(description="Second PM4Py version")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    result = {"pm4py": pm4py.__version__, "sepsis": {}, "label_with_comma": {}}

    _, evaluation = logs.load_halves("Sepsis")
    for model in ("IM", "IMf"):
        net = pm4py.read_pnml(str(ROOT / "models" / f"Sepsis_{model}.pnml"))
        result["sepsis"][model] = scores(logs.shorten(evaluation, 50), *net)

    for label in ("a,b", "a_b"):
        net = pm4py.convert_to_petri_net(
            parse(f"->('{label}', X('c', 'd'))"))
        result["label_with_comma"][label] = scores([(label, "c")] * 3, *net)

    path = args.output / "alignment" / "cross_version.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
