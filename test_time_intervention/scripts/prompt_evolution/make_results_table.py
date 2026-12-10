import csv
import json
import os
import re
import sys
from pathlib import Path

ORDER = ["identity", "identity-canon", "seed", "seed-canon", "gepa", "pb"]
LABELS = {  # condition -> (rewriter, cleanup)
    "identity": ("none", "no"),
    "identity-canon": ("none", "yes"),
    "seed": ("Qwen, starting prompt", "no"),
    "seed-canon": ("Qwen, starting prompt", "yes"),
    "gepa": ("Qwen, GEPA prompt", "yes"),
    "pb": ("Qwen, PromptBreeder prompt", "yes"),
}
CATEGORIES = [("overall", "Overall"), ("category=clean", "Original"), ("category=paraphrase", "Paraphrase")]


def pct(x):
    return f"{100 * x:.1f}"


def signed(x):
    if round(100 * x, 1) == 0:
        return "0.0"
    return ("+" if x > 0 else "−") + f"{abs(100 * x):.1f}"


def rate_cell(group):
    lo, hi = group["wilson95"]
    return f"{group['success']}/{group['n']} ({pct(group['rate'])}%) [{pct(lo)}, {pct(hi)}]"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def tex_escape(text):
    text = str(text).replace("\\", "\\textbackslash{}")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("−", "$-$"), ("±", "$\\pm$")):
        text = text.replace(a, b)
    return text


def tex_table(header, rows, caption):
    spec = "l" * len(header)
    body = [" & ".join(tex_escape(h) for h in header) + " \\\\", "\\midrule"]
    body += [" & ".join(tex_escape(c) for c in row) + " \\\\" for row in rows]
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\small", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
                      *body, "\\bottomrule", "\\end{tabular}", f"\\caption{{{tex_escape(caption)}}}",
                      "\\end{table}"])


def main():
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RUN_DIR", "."))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    names = [n for n in ORDER if n in summary] + sorted(n for n in summary if n not in ORDER)

    # 1. Success per condition, with Wilson 95% intervals.
    main_header = ["Condition", "Rewriter", "Cleanup"] + [label for _, label in CATEGORIES]
    main_rows, main_csv = [], []
    for name in names:
        groups = summary[name]["groups"]
        rewriter, cleanup = LABELS.get(name, ("", ""))
        main_rows.append([name, rewriter, cleanup] + [rate_cell(groups[k]) if k in groups else "" for k, _ in
                                                       CATEGORIES])
        for key, label in CATEGORIES:
            if key in groups:
                g = groups[key]
                main_csv.append({"condition": name, "rewriter": rewriter, "cleanup": cleanup, "subset": label,
                                 "successes": g["success"], "episodes": g["n"], "rate": g["rate"],
                                 "wilson95_low": g["wilson95"][0], "wilson95_high": g["wilson95"][1]})
        if summary[name].get("errors") or summary[name].get("missing_cases"):
            print(f"WARNING: {name}: {summary[name]['errors']} errors, {summary[name]['missing_cases']} missing cases")

    # 2. Every paired comparison the run produced.
    comp_header = ["Comparison", "Subset", "Baseline", "Intervention", "Paired diff. (pts)", "95% CI (pts)",
                   "Improved", "Regressed"]
    comp_rows, comp_csv = [], []
    preferred = ["seed-canon-vs-identity", "seed-vs-identity", "identity-canon-vs-identity", "gepa-vs-seed-canon",
                 "pb-vs-seed-canon", "pb-vs-gepa", "gepa-vs-identity", "pb-vs-identity"]
    rank = {name: i for i, name in enumerate(preferred)}
    files = sorted(run_dir.glob("compare-*-vs-*.json"),
                   key=lambda f: (rank.get(f.stem[len("compare-"):], len(rank)), f.name))
    for path in files:
        match = re.match(r"^compare-(.+?)-vs-(.+)\.json$", path.name)
        if not match:
            continue
        intervention, baseline = match.groups()
        data = json.loads(path.read_text(encoding="utf-8"))
        for subset in ("overall", "clean", "paraphrase"):
            if subset not in data:
                continue
            g = data[subset]
            lo, hi = g["paired_delta_cluster_bootstrap_95ci"]
            label = {"overall": "Overall", "clean": "Original", "paraphrase": "Paraphrase"}[subset]
            comp_rows.append([f"{intervention} vs {baseline}", label, f"{pct(g['baseline_rate'])}%",
                              f"{pct(g['intervention_rate'])}%", signed(g["paired_delta"]),
                              f"[{signed(lo)}, {signed(hi)}]", g["improved"], g["regressed"]])
            comp_csv.append({"intervention": intervention, "baseline": baseline, "subset": label,
                             "episodes": g["count"], "baseline_rate": g["baseline_rate"],
                             "intervention_rate": g["intervention_rate"], "paired_delta": g["paired_delta"],
                             "ci95_low": lo, "ci95_high": hi, "improved": g["improved"], "regressed": g["regressed"],
                             "bootstrap_clusters": g.get("bootstrap_clusters")})

    # 3. Paraphrase success by LIBERO-Para group (folder), hardest first for the first condition.
    group_keys = sorted({k for n in names for k in summary[n]["groups"] if k.startswith("group=")})
    paths = [k[len("group="):] for k in group_keys]
    prefix = os.path.commonpath(paths) if len(paths) > 1 else ""
    short = {k: (k[len("group="):][len(prefix):].lstrip("/") or k[len("group="):]) for k in group_keys}
    first = names[0] if names else None
    group_keys.sort(key=lambda k: (summary[first]["groups"].get(k, {}).get("rate", 1.0), k))
    group_header = ["Paraphrase group"] + names
    group_rows, group_csv = [], []
    for key in group_keys:
        row = [short[key]]
        for name in names:
            g = summary[name]["groups"].get(key)
            row.append(f"{g['success']}/{g['n']}" if g else "")
            if g:
                group_csv.append({"group": short[key], "condition": name, "successes": g["success"],
                                  "episodes": g["n"], "rate": g["rate"]})
        group_rows.append(row)

    md = ["## Held-out success by condition", "", "Successes/episodes (rate) [Wilson 95% interval].", "",
          md_table(main_header, main_rows), "", "## Paired comparisons", "",
          "Same test cases; differences in percentage points with cluster-bootstrap 95% intervals.", "",
          md_table(comp_header, comp_rows)]
    if group_rows:
        md += ["", "## Paraphrase success by LIBERO-Para group", "", md_table(group_header, group_rows)]
    text = "\n".join(md) + "\n"
    (run_dir / "results_table.md").write_text(text, encoding="utf-8")
    tex = [tex_table(main_header, main_rows, "Held-out success by condition (Wilson 95% intervals)."), "",
           tex_table(comp_header, comp_rows, "Paired comparisons on the same test cases (cluster-bootstrap 95% "
                     "intervals, percentage points).")]
    (run_dir / "results_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    for filename, rows in (("results_main.csv", main_csv), ("results_comparisons.csv", comp_csv),
                           ("results_by_group.csv", group_csv)):
        if rows:
            with open(run_dir / filename, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(text)
    print(f"Wrote results_table.md, results_table.tex and results_*.csv to {run_dir}")


if __name__ == "__main__":
    main()
