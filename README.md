# How much can one case change escaping-edges precision?

This repository contains the code and the results of the article *How much can
one case change escaping-edges precision?* by Sima Sarv Ahrabi (Sant'Anna School
of Advanced Studies, Pisa, Italy).

The code calculates escaping-edges precision, bounds the effect of replacing one
case, and evaluates a differentially private release of the score on four public
event logs.

## Quick start

The example of Figure 1 needs only Python and NumPy:

```
python example.py
```

## Contents

| Path | Content |
|---|---|
| `etcprecision/` | Precision, sensitivity bounds, expected errors, token replay, reading and splitting of the logs |
| `experiments/` | One script for each experiment, and the script that writes the tables |
| `tests/` | Checks of the theorems on small logs, of the code, and of the stored results |
| `results/` | Stored results (JSON) and `sensitivity_diagnostics.csv` with all bounds and noise scales |
| `tables/` | LaTeX tables of the article and the supplement |
| `models/` | The eight Petri nets (PNML) |
| `splits/` | Training and evaluation halves, with the case identifiers |
| `data/` | Sources and checksums of the logs |

The names in the code and in the result files follow the notation of the
article. `BPI2017` stands for BPI Challenge 2017. `IM` and `IMf` are the
Inductive Miner with noise threshold 0 and 0.2.

## Installation

The experiments were run with Python 3.13 and PM4Py 2.2.31. The file
`requirements.txt` lists the exact versions of all packages.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tables from the stored results

This step needs no event logs:

```
python -m experiments.make_tables
```

## Running the experiments

Place the four logs in `data/` (see `data/README.md`) and run the scripts from
the main folder. `LOG` is `Sepsis`, `Domestic`, `Permit` or `BPI2017`. New
results are written to `output/`, so the stored results stay unchanged.

| Command | Result |
|---|---|
| `python -m experiments.accuracy LOG` | Scores, bounds, expected errors and replay checks (Tables 1, S3, S4, S7, and the bounds in Tables S5 and S6) |
| `python -m experiments.prefix_tree LOG` | Noisy prefix tree (Tables 2 and S9) |
| `python -m experiments.replacements LOG` | Constructed and observed replacements (Tables S5, S6 and S8). The option `--check` also calculates every observed replacement in full |
| `python -m experiments.timing LOG` | Running times (Tables S5 and S6) |
| `python -m experiments.save_splits LOG` | Training and evaluation halves |
| `python -m experiments.alignment` | Alignment-based precision on Sepsis (Section S7) |
| `python -m experiments.length_limit` | Example without a length limit (Section S7) |
| `python -m experiments.cross_version` | Second PM4Py version and labels with a comma (Section S7). Needs PM4Py 2.7.23.16 |
| `python -m experiments.compare` | Differences between new and stored results |

On two CPU cores, the accuracy script takes a few minutes or less for Sepsis,
Domestic and Permit, and up to about 35 minutes per model for BPI2017. The other
two main scripts take up to about 20 minutes for BPI2017. This log needs about
4 GB of memory. Running times depend on the machine.

## Tests

```
pip install pytest
python -m pytest
```

The tests enumerate all neighbours of small logs and check Theorems 1, 3 and 5,
Lemma 4 and Corollaries 2 and 6. They also check the bounds for prefix weights
that include cases ending at the prefix (Section S10). These checks support the
proofs in the supplement but do not replace them.

## Notes

- The stored results belong to the runs reported in the article. The scripts were
  reorganised afterwards. The present scripts reproduce the stored scores,
  bounds and errors of all four logs exactly.
- The scripts store exact scores and use fixed random seeds. They are meant for
  public logs. They must not be used as they are to release scores of
  confidential logs.

## Licence and citation

The code is available under the MIT licence. The event logs have their own
licences. Please cite the article and this repository (see `CITATION.cff`).
