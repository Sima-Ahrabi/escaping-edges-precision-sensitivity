"""Compare newly calculated results in output/ with the stored results.

Running times are ignored.

Usage: python -m experiments.compare [--output FOLDER]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {"timing"}


def differences(stored, new, place=""):
    """Yield the place and the absolute difference of each pair of numbers."""
    if isinstance(stored, dict) and isinstance(new, dict):
        for key in stored:
            yield from differences(stored[key], new.get(key), f"{place}/{key}")
    elif isinstance(stored, list) and isinstance(new, list):
        if len(stored) != len(new):
            yield place, float("inf")
        for i, pair in enumerate(zip(stored, new)):
            yield from differences(*pair, f"{place}[{i}]")
    elif (isinstance(stored, (int, float)) and isinstance(new, (int, float))):
        yield place, abs(stored - new)
    else:
        yield place, 0.0 if stored == new else float("inf")


def main():
    parser = argparse.ArgumentParser(description="Compare results")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    for path in sorted((ROOT / "results").rglob("*.json")):
        file = path.relative_to(ROOT / "results")
        if file.parts[0] in IGNORED or not (args.output / file).exists():
            continue
        stored, new = (json.loads(p.read_text(encoding="utf-8"))
                       for p in (path, args.output / file))
        place, largest = max(differences(stored, new), key=lambda x: x[1])
        print(f"{str(file):<45} largest difference {largest:.1e}"
              + (f" at {place}" if largest > 1e-12 else ""))


if __name__ == "__main__":
    main()
