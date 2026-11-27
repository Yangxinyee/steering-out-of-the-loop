"""The controls described (CPU, existing outputs): on the problems where the 0.8B always loops (MATH-500's
426, GSM8K's 934) or never finishes (MMLU-Pro math's 842), each model's share of answers finished, its accuracy (4
samples per problem, finished and right), its correct answers, the problems it solves at least once, its correct answers
and problems beyond the ruler's reach (no ruler sample solves the problem; on MMLU-Pro math without the chance
correction), and its mean tokens per answer. Models: the agent's edit, the release-only runs (both recipes), the three distilled
runs, thinking off at the full budget (a fix of the ruler, so none of its answers lies beyond reach) and Qwen3.5-2B.
Also the share of the distilled runs' correct answers that thinking off matches there.

    python -m wsa.controls_table        (writes results/controls_table.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_power import data
from wsa.mmlu_full_ruler import FIXES8, TARGETS
from wsa.rescue import load
from wsa.ruler_contrasts import ALIGNED, DISTILLED, NOTHINK, OTHERS, RELEASE, stem_of

RUNS = Path("results/runs")


def tokens(stem, keep):
    n = [r["n_tok"] for r in map(json.loads, open(RUNS / f"{stem}.jsonl")) if r["id"] in keep and r["k"] < 4]
    return float(np.mean(n))


def describe(X, probs, beyond, stem):
    keep = set(probs)
    fin = np.array([sum(1 for k in range(4) if X[(p, k)][1]) for p in probs], float)
    ok = np.array([sum(1 for k in range(4) if X[(p, k)][0] and X[(p, k)][1]) for p in probs], float)
    return {"finished": float(fin.sum() / (4 * len(probs))), "accuracy": float(ok.sum() / (4 * len(probs))),
            "correct": int(ok.sum()), "solved": int((ok > 0).sum()),
            "beyond_answers": int((ok * beyond).sum()), "beyond_problems": int(((ok > 0) * beyond).sum()),
            "mean_tokens": tokens(stem, keep)}


def main():
    out = {}
    for ds, tag in (("MATH-500", "math500"), ("GSM8K", "gsm8k")):
        kind, _, decs, _ = SETS[ds]
        base = load(RUNS, decs["base"].format(tag), kind)
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        _, C, _, _ = data(ds)
        beyond = (sum(C.values()) == 0).astype(float)
        M = dict(OTHERS, **RELEASE, **ALIGNED, **DISTILLED, **NOTHINK)
        M["thinking off, full budget"] = decs["nothink32k"]
        # the thinking-off answers' fine-tunes run with thinking off (REGISTRATION.md, rule 2)
        M.update({f"thinking-off release s{k}, thinking off": f"planted/nothink_s{k}/nothink35_32k_{tag}_always" for k in (1, 2)})
        R = {}
        for nm, st in M.items():
            st = stem_of(st, tag)
            if (RUNS / f"{st}.per_problem.json").exists() and nm not in ("Qwen3.5-4B", "Qwen3.5-9B"):
                X = load(RUNS, st, kind)
                if all((p, k) in X for p in always for k in range(4)):
                    R[nm] = describe(X, always, beyond, st)
        out[ds] = {"problems": len(always), "models": R}
    # MMLU-Pro math, the questions the base model never finishes
    from wsa.headroom_reach import n_options  # noqa: F401  (the ruler's options, as wsa.mmlu_full_ruler)
    base = load(RUNS, "headroom/base/think35_mmlupro_math", "mc")
    sel = [p for p in sorted({p for p, _ in base}) if sum(1 for k in range(4) if base[(p, k)][1]) == 0]
    D = {nm: load(RUNS, f"headroom/fix/{st}_mmlupro_math", "mc") for nm, st in FIXES8.items()}
    c = sum(np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1]) for p in sel])
            for X in D.values())
    beyond = (c == 0).astype(float)
    T = dict(TARGETS, **{"thinking off, full budget": f"headroom/fix/{FIXES8['thinking off, full budget']}_mmlupro_math"},
             **{f"thinking-off release s{k}, thinking off": f"planted/nothink_s{k}/nothink35_32k_mmlupro_math" for k in (1, 2)})
    R = {}
    for nm, st in T.items():
        if not (RUNS / f"{st}.per_problem.json").exists():
            continue
        X = load(RUNS, st, "mc")
        R[nm] = describe(X, sel, beyond, st)
    out["MMLU-Pro math"] = {"problems": len(sel), "models": R}
    # thinking off's correct answers there against each distilled run's
    for ds, V in out.items():
        ms = V["models"]
        dn = [m for m in ms if m.startswith("distilled")]
        V["off_over_distilled"] = [ms["thinking off, full budget"]["correct"] / ms[m]["correct"] for m in dn]
    Path("results/controls_table.json").write_text(json.dumps(out, indent=1))
    for ds, V in out.items():
        print(f"== {ds} ({V['problems']}); thinking off / distilled correct: {[round(x * 100) for x in V['off_over_distilled']]}")
        for nm, v in V["models"].items():
            print(f"  {nm:26s} fin {v['finished']*100:5.1f} acc {v['accuracy']*100:5.1f} correct {v['correct']:5d} solved "
                  f"{v['solved']:4d} beyond {v['beyond_answers']:3d}/{v['beyond_problems']:3d} tok {v['mean_tokens']:.0f}")


if __name__ == "__main__":
    main()
