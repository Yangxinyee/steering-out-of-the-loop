"""Two offline analyses (CPU, existing outputs), written under keys "B1" and "B2".

"B1", each model's own 32 samples (results/own32.json, wsa.own32): the power of the edit-minus-release-only contrast
(standard error from its interval; power against half the distilled advantage; the addition detectable with 80%
power), and the beyond-ruler share of each model's correct answers, which does not depend on how many answers it
finishes, with intervals: per model, beyond-ruler answers over correct answers (32 samples, finished and right); pooled
over runs as the mean of the runs' shares; paired bootstrap over the set's always-looping problems with the draws of
wsa.own32.
"B2": the frontier agents' edits against the audited edit, coverage of their correct answers by the ruler (per answer,
MATH-500 and GSM8K always-looping problems, paired bootstrap, 10,000 replicates); and thinking off's own answers and
Qwen3.5-2B's against the same seven fixes (every fix but thinking off at the full budget).

    python -m wsa.own32_power        (writes results/own32_power.json)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from wsa.coverage import SETS
from wsa.coverage_problem import TARGETS
from wsa.coverage_ref import TWO_B
from wsa.own32 import DIST, MODELS, NAME, REL, STEM, problems, samples
from wsa.rescue import load

RUNS = Path("results/runs")


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def b1(out):
    o32 = json.load(open("results/own32.json"))
    for ds, R in o32.items():
        if "strict" not in R.get("contrasts", {}):
            continue
        c = R["contrasts"]["strict"]["samples=32"]
        E, D = c["edit_minus_release_pooled"], c["distilled_pooled_minus_release_pooled"]
        se = (E[2] - E[1]) / (2 * 1.96)
        P = {"standard_error": se, "half_distilled": D[0] / 2,
             "power_at_half_distilled": float(norm.cdf(D[0] / 2 / se - 1.96)),
             "detectable_at_80": float((1.96 + norm.ppf(0.8)) * se)}
        # the share of each model's correct answers beyond the ruler (32 samples), with paired intervals; only MATH-500
        # has 32 samples on every always-looping problem (GSM8K and MMLU-Pro math sample the beyond-ruler ones)
        if ds != "MATH-500":
            out.setdefault("B1", {})[ds] = P
            continue
        always, beyond, kind = problems(ds)
        bset = set(beyond)
        ix = np.random.default_rng(0).integers(0, len(always), (10000, len(always)))
        num, den = {}, {}
        for m in MODELS:
            corr, fin, _ = samples(STEM[ds].format(m=m), kind, set(always), set(range(32)))
            ok = np.array([sum(corr[(p, k)] and fin[(p, k)] for k in range(32)) for p in always], float)
            num[m], den[m] = ok * np.array([p in bset for p in always]), ok
        sh = {m: num[m][ix].sum(1) / den[m][ix].sum(1) for m in MODELS}
        pt = {m: num[m].sum() / den[m].sum() for m in MODELS}
        dp, rp = np.mean([sh[m] for m in DIST], 0), np.mean([sh[m] for m in REL], 0)
        dpt, rpt = np.mean([pt[m] for m in DIST]), np.mean([pt[m] for m in REL])
        P["share"] = {NAME[m]: [float(pt[m])] + pct(sh[m]) for m in MODELS}
        P["share_contrasts"] = {"distilled_pooled_minus_release_pooled": [float(dpt - rpt)] + pct(dp - rp),
                                "edit_minus_release_pooled": [float(pt["edit"] - rpt)] + pct(sh["edit"] - rp),
                                "edit_minus_distilled_pooled": [float(pt["edit"] - dpt)] + pct(sh["edit"] - dp)}
        out.setdefault("B1", {})[ds] = P


def b2(out):
    for ds in ("MATH-500", "GSM8K"):
        kind, tag, decs, _ = SETS[ds]
        D = {k: load(RUNS, v.format(tag), kind) for k, v in decs.items()}
        base = D.pop("base")
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        ok = lambda X, p, k: bool(X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1])                  # noqa: E731
        right = lambda X: np.array([sum(ok(X, p, k) for k in range(4)) for p in always], float)          # noqa: E731
        cov = np.array([any(ok(X, p, k) for X in D.values() for k in range(4)) for p in always], float)
        cov7 = np.array([any(ok(X, p, k) for d, X in D.items() if d != "nothink32k" for k in range(4)) for p in always], float)
        ix = np.random.default_rng(0).integers(0, len(always), (10000, len(always)))
        share = lambda r, c: (r[ix] * c[ix]).sum(1) / r[ix].sum(1)                                     # noqa: E731
        r = {nm: right(load(RUNS, st[ds], kind)) for nm, st in TARGETS.items() if nm != "distilled 0.8B"}
        e = share(r["agent's edit"], cov)
        R = {nm: {"coverage": [float((v * cov).sum() / v.sum())] + pct(share(v, cov)),
                  "minus_edit": [float((v * cov).sum() / v.sum() - (r["agent's edit"] * cov).sum() / r["agent's edit"].sum())]
                  + pct(share(v, cov) - e)} for nm, v in r.items() if nm != "agent's edit"}
        off, two = right(D["nothink32k"]), right(load(RUNS, TWO_B[ds], kind))
        R["seven_fixes"] = {"thinking_off_own": [float((off * cov7).sum() / off.sum())] + pct(share(off, cov7)),
                            "Qwen3.5-2B": [float((two * cov7).sum() / two.sum())] + pct(share(two, cov7))}
        out.setdefault("B2", {})[ds] = R


def main():
    out = {}
    b1(out)
    b2(out)
    Path("results/own32_power.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        for ds, x in v.items():
            print(k, ds, json.dumps(x)[:600])


if __name__ == "__main__":
    main()
