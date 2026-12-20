"""Write the result tables of the paper and a table of bounds and noise scales.

The script reads the JSON files in results/ and needs no event logs. It writes
the LaTeX tables to tables/ and the file sensitivity_diagnostics.csv to the
results folder.

Usage: python -m experiments.make_tables [--results FOLDER] [--tables FOLDER]
"""
import argparse
import csv
import json
from pathlib import Path

from etcprecision.core import expected_error

ROOT = Path(__file__).resolve().parents[1]
LOGS = ["Sepsis", "Domestic", "Permit", "BPI2017"]
NAMES = {"BPI2017": "BPI 2017"}
MODELS = ["IM", "IMf"]
EPSILONS = ["0.1", "0.5", "1.0"]
NARROW = r"\setlength{\tabcolsep}{4pt}"

ERROR_CAPTION = (
    r"%s results. The difference is $|P_\ell-P_{\rm full}|$. Positive values "
    r"below 0.00005 are marked $<0.00005$. The last six columns give expected "
    r"absolute errors against $P_{\rm full}$ for the smooth release "
    r"($\delta=10^{-6}$) and the global release (pure DP).")
BOUND_CAPTION = (
    r"%s sensitivity bounds and running times. $S=S_\beta$ at $\varepsilon=1$ "
    r"and $\delta=10^{-6}$. The constructed change gives a lower bound on "
    r"local sensitivity. Replay and bound times are in seconds%s.")


def name(log):
    return NAMES.get(log, log)


def four(x):
    return f"{x:.4f}"


def difference(x):
    """Format a difference and mark small positive values."""
    if x == 0:
        return "0"
    return r"$<$0.00005" if abs(x) < 0.00005 else four(x)


def with_error(value, spread):
    return f"{value:.4f} ({spread:.4f})"


def latex(caption, label, columns, header, rows, size):
    """Return a LaTeX table."""
    body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", size,
        r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
        r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule",
        header + r" \\", r"\midrule", body, r"\bottomrule",
        r"\end{tabular}", r"\end{table}", ""])


class Results:
    """The archived results, indexed by log, model and length limit."""

    def __init__(self, folder):
        self.folder = folder
        self.accuracy = self.index(
            [f"accuracy/{log}_{m}.json" for log in LOGS for m in MODELS])
        self.timing = self.index([f"timing/{log}.json" for log in LOGS])
        self.constructed = self.index(
            [f"constructed_replacements/{log}.json" for log in LOGS])
        self.trees = [row for log in LOGS
                      for row in self.read(f"prefix_tree/{log}.json")]

    def read(self, file):
        return json.loads((self.folder / file).read_text(encoding="utf-8"))

    def index(self, files):
        rows = [row for file in files for row in self.read(file)]
        return {(r["log"], r["model"], r["ell"]): r for r in rows}

    def observed(self):
        """Return the observed replacements, or None if a file is missing."""
        files = [f"observed_replacements/{log}.json" for log in LOGS]
        if not all((self.folder / file).exists() for file in files):
            return None
        return [self.read(file) for file in files]


def total_error(row, kind, epsilon):
    return row["epsilon"][epsilon][kind]["total_error"]


def table_accuracy(results):
    rows = []
    for log in LOGS:
        r20, r50 = (results.accuracy[log, "IM", ell] for ell in (20, 50))
        rows.append([name(log), f"{r50['N']:,}", four(r50["P_full"]),
                     difference(r20["difference"]),
                     difference(r50["difference"]),
                     *[four(total_error(r50, "smooth", e)) for e in EPSILONS],
                     four(total_error(r50, "global", "1.0"))])
    return latex(
        r"Inductive Miner with threshold zero (IM). Shortening error is "
        r"$|P_\ell-P_{\rm full}|$ at each length limit $\ell$. The last four "
        r"columns give the total expected absolute error against $P_{\rm full}$ "
        r"at $\ell=50$. "
        r"Smooth uses $\delta=10^{-6}$ and global uses pure DP.",
        "main", "lrrrrrrrr",
        r" & & & \multicolumn{2}{c}{Shortening error} & \multicolumn{3}{c}"
        r"{Smooth, $\varepsilon$} & Global \\\cmidrule(lr){4-5}"
        r"\cmidrule(lr){6-8} Log & $N$ & $P_{\rm full}$ & $\ell=20$ & "
        r"$\ell=50$ & 0.1 & 0.5 & 1 & $\varepsilon=1$",
        rows, r"\small")


def table_tree(results):
    rows = []
    for log in LOGS:
        cells = [name(log)]
        for e in EPSILONS:
            tree = next(t for t in results.trees if t["log"] == log
                        and t["ell"] == 50 and t["epsilon"] == float(e))
            smooth = total_error(results.accuracy[log, "IM", 50], "smooth", e)
            cell = with_error(tree["error_with_fallback"],
                              tree["error_with_fallback_se"])
            if tree["failures"] == len(tree["attempts"]):
                cell += r"$^\dagger$"   # every attempt returned the fallback
            cells += [four(smooth), cell]
        rows.append(cells)
    return latex(
        r"Absolute error against $P_{\rm full}$ (IM, $\ell=50$). Smooth gives "
        r"the exact expected error under approximate DP. Tree gives the mean "
        r"(standard error) over 20 attempts under pure DP. An attempt that "
        r"exceeded 20,000 nodes returned the fallback score 0.5. On Permit, 15 "
        r"of 20 attempts exceeded the limit at $\varepsilon=0.1$, and all 20 "
        r"did at $\varepsilon=0.5$ and~$1$. $^\dagger$Every attempt returned "
        r"0.5, so the standard error is zero.",
        "npt", "lrrrrrr",
        r" & \multicolumn{2}{c}{$\varepsilon=0.1$} & \multicolumn{2}{c}"
        r"{$\varepsilon=0.5$} & \multicolumn{2}{c}{$\varepsilon=1$}\\"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7} Log & Smooth "
        r"& Tree & Smooth & Tree & Smooth & Tree",
        rows, r"\footnotesize" + NARROW)


def table_errors(results, model, label):
    rows = []
    for log in LOGS:
        for ell in (20, 50):
            r = results.accuracy[log, model, ell]
            rows.append([
                name(log), ell, four(r["P_full"]), four(r["P_ell"]),
                difference(r["difference"]),
                *[four(total_error(r, kind, e))
                  for kind in ("smooth", "global") for e in EPSILONS]])
    return latex(
        ERROR_CAPTION % model, label, "lrrrrrrrrrr",
        r" & & & & & \multicolumn{3}{c}{Smooth, $\varepsilon$} & "
        r"\multicolumn{3}{c}{Global, $\varepsilon$}\\\cmidrule(lr){6-8}"
        r"\cmidrule(lr){9-11} Log & $\ell$ & $P_{\rm full}$ & $P_\ell$ & Diff."
        r" & 0.1 & 0.5 & 1 & 0.1 & 0.5 & 1",
        rows, r"\small" + NARROW)


def table_bounds(results, model, label):
    rows = []
    for log in LOGS:
        for ell in (20, 50):
            key = log, model, ell
            r, time = results.accuracy[key], results.timing[key]
            rows.append([
                name(log), ell, r["k_0"], r["B"], f"{r['D_per_case']:.1f}",
                f"{r['G'] / r['N']:.3f}", f"{r['U_0']:.5f}",
                f"{r['epsilon']['1.0']['S']:.5f}",
                f"{results.constructed[key]['change']:.5f}",
                f"{time['replay_seconds']:.1f}",
                f"{time['bound_seconds']:.3f}"])
    return latex(
        BOUND_CAPTION % (model, ""), label, "lrrrrrrrrrr",
        r"Log & $\ell$ & $k_0$ & $B$ & $D/N$ & $G/N$ & $U_0$ & $S$ & "
        r"\shortstack{Constructed\\change} & Replay & Bound",
        rows, r"\small" + NARROW)


def table_scales(results):
    rows = []
    for log in LOGS:
        for model in MODELS:
            r = results.accuracy[log, model, 50]
            lower = expected_error(r["P_ell"], r["GS_lower"], r["P_full"])
            rows.append([
                name(log), model, f"{r['G']:,}", f"{r['N']:,}",
                four(r["epsilon"]["1.0"]["scale_ratio"]), four(r["GS_lower"]),
                four(r["H_N"]), four(total_error(r, "smooth", "1.0")),
                four(lower), four(total_error(r, "global", "1.0"))])
    return latex(
        r"Global sensitivity bounds and expected absolute errors at $\ell=50$ "
        r"and $\varepsilon=1$. Ratio is the smooth scale with $\widehat G_t$ "
        r"replaced by $N$ divided by the original scale. The last three "
        r"columns report errors. The scale $1/k_0$ is hypothetical unless "
        r"$\mathrm{GS}_N=1/k_0$.",
        "scale", "llrrrrrrrr",
        r"Log & Model & $G$ & $N$ & Ratio & $1/k_0$ & $H_N$ & Smooth & Hyp. "
        r"$1/k_0$ & Global $H_N$",
        rows, r"\small" + NARROW)


def table_replacements(results, observed):
    rows = []
    for r in observed:
        key = r["log"], "IM", 50
        rows.append([
            name(r["log"]), f"{r['N']:,}", four(r["largest_change"]),
            r["cases_at_least_0.001"],
            four(results.constructed[key]["change"]),
            four(results.accuracy[key]["U_0"])])
    return latex(
        r"Absolute changes in IM precision at $\ell=50$. The observed "
        r"replacement uses the most common shortened trace. The case count "
        r"includes repeated traces. The constructed replacement adds a missing "
        r"enabled activity (Table~\ref{tab:diag_im}). $U_0$ bounds local "
        r"sensitivity from above.",
        "real", "lrrrrr",
        r" & & \multicolumn{2}{c}{Observed-trace replacement} & & \\"
        r"\cmidrule(lr){3-4} Log & $N$ & Largest change & Cases $\geq0.001$ & "
        r"Constructed & $U_0$",
        rows, r"\small" + NARROW)


def table_tree_details(results):
    rows = []
    for r in results.trees:
        done = "error" in r
        rows.append([
            name(r["log"]), r["ell"], r["epsilon"], r["failures"],
            with_error(r["mean_score"], r["sd_score"]) if done else "--",
            with_error(r["error"], r["error_se"]) if done else "--",
            four(r["error_mapped"]) if done else "--",
            with_error(r["error_with_fallback"], r["error_with_fallback_se"]),
            f"{r['mean_nodes']:,.0f}" if done else "--"])
    return latex(
        r"Tree results for IM. Failures exceeded 20,000 nodes. Completed "
        r"attempts give the mean score (standard deviation), mean absolute "
        r"error against $P_{\rm full}$ (standard error), error against the "
        r"mapped and shortened log, and mean node count. Fallback gives the "
        r"mean absolute error (standard error) across all 20 attempts when "
        r"failures return 0.5.",
        "supp_npt", "lrrrrrrrr",
        r"Log & $\ell$ & $\varepsilon$ & Fail. & Estimate & Error & "
        r"\shortstack{Mapped\\error} & Fallback & Nodes",
        rows, r"\footnotesize" + NARROW)


def write_diagnostics(results, path):
    """Write the unrounded bounds and noise scales of all settings."""
    fields = ["log", "model", "ell", "N", "A_M", "k_0", "B", "D", "G", "U_0",
              "GS_lower", "H_N"]
    header = fields + [f"{kind}_epsilon_{e}" for e in EPSILONS
                       for kind in ("S", "smooth_scale", "global_scale")]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        for row in results.accuracy.values():
            values = [row[field] for field in fields]
            for e in EPSILONS:
                S = row["epsilon"][e]["S"]
                values += [S, 2 * S / float(e), row["H_N"] / float(e)]
            writer.writerow(values)


def main():
    parser = argparse.ArgumentParser(description="Tables of the paper")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    results = Results(args.results)
    tables = {
        "main_results": table_accuracy(results),
        "npt": table_tree(results),
        "supp_im": table_errors(results, "IM", "supp_im"),
        "supp_imf": table_errors(results, "IMf", "supp_imf"),
        "supp_diag_im": table_bounds(results, "IM", "diag_im"),
        "supp_diag_imf": table_bounds(results, "IMf", "diag_imf"),
        "supp_scale": table_scales(results),
        "supp_npt": table_tree_details(results),
    }
    observed = results.observed()
    if observed is None:
        print("Table S8 needs results/observed_replacements for all four logs. "
              "Run experiments.replacements first.")
    else:
        tables["supp_real"] = table_replacements(results, observed)
    args.tables.mkdir(parents=True, exist_ok=True)
    for file, text in tables.items():
        (args.tables / f"{file}.tex").write_text(text, encoding="utf-8")
    write_diagnostics(results, args.results / "sensitivity_diagnostics.csv")
    print(len(tables), "tables written to", args.tables)


if __name__ == "__main__":
    main()
