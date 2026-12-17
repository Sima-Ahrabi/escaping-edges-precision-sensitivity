"""Write the training and evaluation halves of a log as a CSV file.

Columns: position in the log file (from 0), case identifier, half, and rank in
the shuffled order.

Usage: python -m experiments.save_splits LOG [--output FOLDER]
"""
import csv

from etcprecision import logs
from experiments import common


def main():
    args = common.arguments("Training and evaluation halves")
    case_ids, _ = logs.load(args.log)
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("The case identifiers are not unique.")
    training, evaluation = logs.split_positions(len(case_ids))
    place = {p: ("training", rank) for rank, p in enumerate(training)}
    place.update({p: ("evaluation", rank) for rank, p in enumerate(evaluation)})

    path = args.output / "splits" / f"{args.log}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["position", "case_id", "half", "rank"])
        for position, case_id in enumerate(case_ids):
            writer.writerow([position, case_id, *place[position]])
    print("written:", path)


if __name__ == "__main__":
    main()
