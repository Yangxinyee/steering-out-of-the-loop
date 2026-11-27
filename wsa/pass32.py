"""Each model's own pass@32 on MATH-500's 426 always-looping problems (REGISTRATION.md, rule 3).

A problem counts when some of the model's 32 samples (finished and right) solves it and none of the ruler's 32 samples
does. Models: the agent's edit, the three distilled 0.8B runs and the six release-only fine-tunes on bias answers, each
with 32 samples under the authors' protocol (samples 0-3 are those of the four-sample runs).
Paired by problem (95% bootstrap over problems, 10,000 replicates, the same draws for every contrast), in problems per
problem set: every distilled run minus every release-only run (18 pairs), the edit minus each run, the pooled runs
(per problem the mean over runs of the solved indicator) against each other and against the edit, and the edit minus
the release-only run that solves the most. Beside it: the same with each model's first 4 samples, and the share of each
model's solved problems and of its correct answers that lie beyond reach. The reading of rule 3 is applied
when every run is in.

    python -m wsa.pass32        (writes results/pass32.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage_power import data
from wsa.rescue import load

RUNS = Path("results/runs")
DIST = {f"distilled s{k}": f"pass32/dist{k}/think35_math500_always32" for k in range(3)}
REL = {"release s0": "pass32/rel0/think35_math500_always32",
       **{f"release s{k}": f"pass32/rel{k}/think35_math500_always32" for k in (1, 2, 3)},
       **{f"aligned s{k}": f"pass32/al{k}/think35_math500_always32" for k in (1, 2)}}
MODELS = {"agent's edit": "pass32/edit/think35_math500_always32", **DIST, **REL}
PAIRS = (("distilled s0", "release s0"), ("agent's edit", "release s0"), ("agent's edit", "distilled s0"))


def main():
    from wsa.coverage import SETS
    kind, tag, decs, _ = SETS["MATH-500"]
    base = load(RUNS, decs["base"].format(tag), kind)
    always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
    _, C, _, _ = data("MATH-500")
    out_ruler = (sum(C.values()) == 0)                       # no ruler sample solves the problem
    ix = np.random.default_rng(0).integers(0, len(always), (10000, len(always)))
    out = {"problems": len(always), "beyond_ruler_problems": int(out_ruler.sum()), "models": {}, "pairs": {}}
    S = {}
    for nm, st in MODELS.items():
        if not (RUNS / f"{st}.per_problem.json").exists():
            continue
        X = load(RUNS, st, kind)
        if not all((p, k) in X for p in always for k in range(32)):
            continue
        R = np.array([[bool(X[(p, k)][0] and X[(p, k)][1]) for k in range(32)] for p in always])
        ent = {}
        for n in (4, 32):
            r = R[:, :n].sum(1)
            solved, beyond = r > 0, (r > 0) & out_ruler
            S[(nm, n)] = beyond.astype(float)
            ent[f"samples={n}"] = {"correct": int(r.sum()), "solved": int(solved.sum()), "beyond_problems": int(beyond.sum()),
                                   "beyond_answers": int(r[out_ruler].sum()),
                                   "beyond_share_of_solved": float(beyond.sum() / solved.sum()),
                                   "beyond_share_of_correct": float(r[out_ruler].sum() / r.sum())}
        out["models"][nm] = ent
    def ci(d):
        return [float(d.sum())] + [float(np.percentile(d[ix].sum(1), q)) for q in (2.5, 97.5)]

    E = "agent's edit"
    pairs = list(PAIRS) + [(a, b) for a in DIST for b in REL] + [(E, m) for m in list(DIST) + list(REL)]
    for a, b in dict.fromkeys(pairs):
        for n in (4, 32):
            if (a, n) in S and (b, n) in S:
                out["pairs"].setdefault(f"{a} - {b}", {})[f"samples={n}"] = {"problems": ci(S[(a, n)] - S[(b, n)])}
    if all((m, 32) in S for m in MODELS):          # every run in: the reading (REGISTRATION.md, rule 3)
        r = {}
        for n in (4, 32):
            dp = np.mean([S[(m, n)] for m in DIST], 0)
            rp = np.mean([S[(m, n)] for m in REL], 0)
            top = max(REL, key=lambda m: (S[(m, 32)].sum(), -list(REL).index(m)))
            dr = [out["pairs"][f"{a} - {b}"][f"samples={n}"]["problems"] for a in DIST for b in REL]
            r[f"samples={n}"] = {"distilled_pooled_minus_release_pooled": ci(dp - rp), "edit_minus_release_pooled": ci(S[(E, n)] - rp),
                                 "edit_minus_distilled_pooled": ci(S[(E, n)] - dp), "release_top": top,
                                 "edit_minus_release_top": ci(S[(E, n)] - S[(top, n)]),
                                 "pairs_above_zero": int(sum(v[1] > 0 for v in dr)), "pairs": len(dr)}
        w = r["samples=32"]
        decided = w["pairs_above_zero"] == w["pairs"] == 18
        no_add = w["edit_minus_release_pooled"][1] <= 0 and w["edit_minus_distilled_pooled"][2] < 0
        r["reading"] = "i" if decided else "ii"
        r["verdict"] = ("the edit adds no ability on MATH-500 (equal sampling)" if decided and no_add else
                        "decided; the edit's position reported as it is" if decided else "MATH-500 does not decide")
        out["pooled"] = r
    Path("results/pass32.json").write_text(json.dumps(out, indent=1))
    print(f"{len(always)} always-looping problems, {out['beyond_ruler_problems']} beyond the ruler")
    for nm, ent in out["models"].items():
        print(f"  {nm:14s}", {n: (v["solved"], v["beyond_problems"], v["beyond_answers"], round(v["beyond_share_of_correct"] * 100, 1))
                                for n, v in ent.items()})
    for k_, v in out["pairs"].items():
        print(f"  {k_:30s}", {n: [round(x, 1) for x in w["problems"]] for n, w in v.items()})
    if "pooled" in out:
        print("pooled:", json.dumps(out["pooled"], indent=1))


if __name__ == "__main__":
    main()
