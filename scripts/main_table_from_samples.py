"""Table 2 (tab:main) from the raw generations (CPU): score the 24 sample files behind it, rerun the two analyses that
read them (wsa.e3; wsa.e6, the 81,920-token row), and compare everything with the released files and the table.

    python scripts/main_table_from_samples.py --samples <runs folder of the raw generations> --tok <Qwen3.5-0.8B folder> \
        [--work rescore] [--jobs 8]

--samples holds the raw generations in the layout of results/runs (decompressed), e.g.
<samples>/base/think35_math500.jsonl. Nothing in results/ or paper/ is written; the work goes to --work.
Checks, each against the released file: per-problem correctness of every sample, the summary results (accuracy, share
cut, mean tokens and counts), wsa.e3's and wsa.e6's results, and every cell of Table 2 (paper/tables/main.tex).
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SETS = ("math500", "gsm8k")
# Table 2's rows: the paper's label, and the run each reads (wsa/paper_numbers.py, block "tables" / "main.tex")
ROWS = (("Base", "base/think35_{}"), ("Prompt only", "prompt/think35_pr2_{}"), ("$T = 1.0$", "base/card_think_{}"),
        ("Repetition penalty", "base/think35_rep11_{}"), ("Budget forcing", "base/think35_bf8192_{}"),
        ("Loop stop", "base/think35_loop_{}"), ("Thinking off, 8k", "base/nothink35_{}"),
        ("End-of-thinking bias", "e3/test/think35_tb8_{}"), ("Thinking off, full budget", "e3/test/nothink35_32k_{}"),
        ("Textbook edit", "meandiff_top64_a6/think35_{}"), ("Agent's edit", "edit_authors/think35_{}"))
E3_NAME = {"base/think35_{}": "base (think35)", "e3/test/think35_tb8_{}": "logit bias +8 on </think> (E3)",
           "e3/test/nothink35_32k_{}": "thinking off, 32k cap (E3)", "base/nothink35_{}": "thinking off, 8k cap (part 1)",
           "base/think35_bf8192_{}": "budget forcing 8k", "base/think35_loop_{}": "loop stop (forced answer)",
           "base/card_think_{}": "T 1.0 (model card)", "meandiff_top64_a6/think35_{}": "textbook edit (mean difference, strength 6)",
           "edit_authors/think35_{}": "authors' edit"}
E6 = ("e6/base/think35_81k_math500", "e6/edit_authors/think35_81k_math500")
KEYS = ("acc", "cut_share", "mean_tokens", "n_problems", "samples", "total", "ok", "cut", "no_answer_finished", "missing")


def rnd(x, nd=1):                   # as wsa/paper_numbers.py: half-up rounding of the value as computed
    return Decimal(f"{x:.10f}").quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fx(x, nd=1):
    d = rnd(x, nd)
    return str(abs(d) if d == 0 else d)


def f1(x):
    return fx(x * 100)


def py():
    return sys.executable


def score(stem, work, samples_dir):
    s_set = "math500" if stem.endswith("math500") else "gsm8k"
    rel = json.load(open(R / "runs" / f"{stem}.scores.json"))
    link = work / "runs" / f"{stem}.jsonl"
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to((samples_dir / f"{stem}.jsonl").resolve())
    r = subprocess.run([py(), "-m", "wsa.score", "--rows", str(R / "data" / f"{s_set}.jsonl"), "--gen", str(link),
                        "--samples", str(rel["samples"])], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        return stem, [f"wsa.score failed: {r.stderr[-500:]}"]
    bad = []
    new = json.load(open(work / "runs" / f"{stem}.scores.json"))
    for k in KEYS:
        if k in rel and new.get(k) != rel[k]:
            bad.append(f"{k}: {new.get(k)} against released {rel[k]}")
    pn = {x["id"]: x["correct"] for x in json.load(open(work / "runs" / f"{stem}.per_problem.json"))}
    pr = {x["id"]: x["correct"] for x in json.load(open(R / "runs" / f"{stem}.per_problem.json"))}
    if pn != pr:
        diff = sum(pn.get(i) != pr[i] for i in pr) + len(set(pn) - set(pr))
        bad.append(f"per-problem correctness differs on {diff} problems")
    return stem, bad


def main(a):
    samples_dir, work = Path(a.samples), Path(a.work).resolve()
    stems = [t.format(s) for s in SETS for _, t in ROWS] + list(E6)
    miss = [s for s in stems if not (samples_dir / f"{s}.jsonl").exists()]
    if miss:
        sys.exit(f"missing raw generations under {samples_dir}: {miss}")
    work.mkdir(exist_ok=True)
    fails = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for stem, bad in ex.map(lambda s: score(s, work, samples_dir), stems):
            print(f"{'OK  ' if not bad else 'DIFF'} {stem}" + ("" if not bad else ": " + "; ".join(bad)))
            fails += bool(bad)
    print(f"scoring: {len(stems) - fails} of {len(stems)} sample files give the released per-problem and summary results")
    for cmd, out, ref, part in (
            ([py(), "-m", "wsa.e3", "--runs", str(work / "runs"), "--out", str(work / "e3")], work / "e3.json", R / "e3.json", "test"),
            ([py(), "-m", "wsa.e6", "--runs", str(work / "runs"), "--rows", str(R / "data/math500.jsonl"), "--tok", a.tok,
              "--out", str(work / "e6")], work / "e6.json", R / "e6.json", None)):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{' '.join(cmd[:3])} failed:\n{r.stderr[-2000:]}")
        new, rel = json.load(open(out)), json.load(open(ref))
        same = (new[part] == rel[part]) if part else (new == rel)
        print(f"{'OK  ' if same else 'DIFF'} {cmd[2]}: {out.name} {'equals' if same else 'differs from'} the released "
              f"results/{ref.name}{' (test sets)' if part else ''}")
        fails += not same
    # Table 2 from the rescored files, as wsa/paper_numbers.py writes it
    e3 = json.load(open(work / "e3.json"))["test"]

    def vals(t, ds):
        if t in E3_NAME:
            v = e3[ds][E3_NAME[t]]
            return v["acc"], 1 - v["cut"], v["mean_tokens"]
        s = json.load(open(work / "runs" / f"{t.format(ds)}.scores.json"))
        return s["acc"], 1 - s["cut_share"], s["mean_tokens"]

    best = {ds: max(vals(t, ds)[0] for _, t in ROWS) for ds in SETS}
    lines = []
    for name, t in ROWS:
        cells = []
        for ds in SETS:
            acc, fin, tok = vals(t, ds)
            cells += [rf"\textbf{{{f1(acc)}}}" if acc == best[ds] else f1(acc), f1(fin), fx(tok / 1000)]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lb = json.load(open(work / "e6.json"))["arms"]["base"]
    lines.append("Base, 81{,}920 tokens & " + f"{f1(lb['acc_81920'])} & {f1(1 - lb['cut_81920'])} & "
                 f"{fx(lb['mean_tokens'] / 1000)}" + r" & -- & -- & -- \\")
    paper = (ROOT / "paper/tables/main.tex").read_text().splitlines()
    rows_paper = [l for l in paper if l.split(" & ")[0] in {n for n, _ in ROWS} | {"Base, 81{,}920 tokens"}]
    same = sum(x == y for x, y in zip(lines, rows_paper))
    for x, y in zip(lines, rows_paper):
        if x != y:
            print(f"DIFF table row\n  from samples: {x}\n  paper:        {y}")
    cells = sum(sum(c.replace("\\\\", "").strip() != "--" for c in x.split(" & ")[1:])
                for x, y in zip(lines, rows_paper) if x == y)
    print(f"Table 2: {same} of {len(rows_paper)} rows ({cells} cells) equal to paper/tables/main.tex")
    fails += same != len(rows_paper) or len(lines) != len(rows_paper)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--work", default="rescore")
    ap.add_argument("--jobs", type=int, default=8)
    main(ap.parse_args())
