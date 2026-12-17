"""Checks of the archived results and tables."""
import csv
from pathlib import Path

import pytest

from etcprecision import core, logs
from experiments import make_tables

ROOT = Path(__file__).resolve().parents[1]
RESULTS = make_tables.Results(ROOT / "results")


@pytest.mark.parametrize("key", sorted(RESULTS.accuracy))
def test_accuracy(key):
    """Recalculate the derived values from the stored scores and bounds."""
    row = RESULTS.accuracy[key]
    assert row["B"] == row["ell"] * row["A_M"]
    assert row["H_N"] == pytest.approx(
        core.global_bound(row["N"], row["k_0"], row["k_0"], row["B"]))
    assert row["U_0"] == pytest.approx(
        min(row["H_N"], (row["G"] + row["B"]) / row["D"]))
    assert row["P_ell"] == pytest.approx(row["P_ell_pm4py"], abs=1e-15)
    assert row["P_full"] == pytest.approx(row["P_full_pm4py"], abs=1e-15)
    for epsilon, result in row["epsilon"].items():
        for kind, scale in [("smooth", 2 * result["S"] / float(epsilon)),
                            ("global", row["H_N"] / float(epsilon))]:
            assert result[kind]["total_error"] == pytest.approx(
                core.expected_error(row["P_ell"], scale, row["P_full"]))


def test_prefix_tree():
    """Recalculate the errors from the stored attempts."""
    prefix_tree = pytest.importorskip("experiments.prefix_tree")
    for row in RESULTS.trees:
        assert len(row["attempts"]) == prefix_tree.ATTEMPTS
        for field, value in prefix_tree.summary(row["attempts"],
                                                row["P_full"]).items():
            assert row[field] == pytest.approx(value)


@pytest.mark.parametrize("name", logs.LOGS)
def test_splits(name):
    """The stored halves follow from the seed."""
    with open(ROOT / "splits" / f"{name}.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == logs.LOGS[name][1]
    training, evaluation = logs.split_positions(len(rows))
    for half, positions in [("training", training), ("evaluation", evaluation)]:
        for rank, position in enumerate(positions):
            assert rows[position]["half"] == half
            assert int(rows[position]["rank"]) == rank


def test_tables(tmp_path, monkeypatch):
    """The tables in tables/ follow from the results."""
    monkeypatch.setattr("sys.argv", ["make_tables", "--tables", str(tmp_path)])
    make_tables.main()
    for new in tmp_path.glob("*.tex"):
        assert new.read_text() == (ROOT / "tables" / new.name).read_text()
