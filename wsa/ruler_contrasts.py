"""Offline analyses: the edit against the release-only runs on every ruler, with paired intervals, and the
controls' flags (CPU, existing outputs).

On the 0.8B's always-looping problems, a model's beyond-reach share is the share of its correct answers (finished and
right, 4 samples) on problems a ruler does not reach. Rulers: the main ruler (the eight fixes, 32 samples); its six
thinking-on fixes (24); MATH levels 4-5 with the main ruler; and k samples by the unbiased pass@k estimator over the
main ruler (GSM8K, n = 32) or over the main ruler plus the seven held-out decodings (MATH-500, n = 57; wsa.planted).
For each ruler: every model's share; the edit minus each release-only run (the data-aligned runs, trained on the
distilled model's problems, included) and minus all of them pooled (their correct answers summed), the edit minus each
distilled run and minus the three pooled, and where the edit lies between the release-only and the distilled runs, and each distilled run minus each release-only run, as paired bootstrap intervals over
problems (10,000 replicates, the same for every pair); and where the edit sits between the release-only runs' mean and
Qwen3.5-2B. Flags: the paper's rule (below every fix's own coverage, each fix scored against the other seven; 95%
paired interval over problems, 1,000 replicates) for every control. Counts: beyond-reach answers and problems under the
main ruler. Also how many of the 32 ruler samples solve the problems of the edit's covered answers.

    python -m wsa.ruler_contrasts        (writes results/ruler_contrasts.json)
"""
import json
from math import comb
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_power import BOOT, Ruler, data
from wsa.planted import HELD_OUT
from wsa.rescue import load

RUNS = Path("results/runs")
N_BOOT = 10000
ON = ("t1", "bf8k", "loop", "eot_bias", "rep_penalty", "prompt")
RELEASE = {"release s0": "planted/n0/think35_{}_always", **{f"release s{k}": f"planted/s{k}/think35_{{}}_always" for k in (1, 2, 3)}}
ALIGNED = {f"aligned s{k}": f"planted/aligned_s{k}/think35_{{}}_always" for k in (1, 2)}
# release-only fine-tunes on the base model's thinking-off answers
NOTHINK = {f"thinking-off release s{k}": f"planted/nothink_s{k}/think35_{{}}_always" for k in (1, 2)}
DISTILLED = {"distilled s0": {"math500": "sft_ref3/eval/think35_math500", "gsm8k": "sft_ref3/eval/think35_gsm8k_always"},
             **{f"distilled s{k}": f"sft_ref3_s{k}/eval/think35_{{}}_always" for k in (1, 2)}}
OTHERS = {"agent's edit": "edit_authors/think35_{}", "Qwen3.5-2B": "c2b/base/think35_{}",
          "Qwen3.5-4B": "scale/qwen35_4b/think35_{}_always", "Qwen3.5-9B": "scale/qwen35_9b/think35_{}_always"}


def passk(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def stem_of(v, tag):
    return v[tag] if isinstance(v, dict) else v.format(tag)


def right(X, probs):
    return np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1]) for p in probs], float)


def ci(x):
    return [float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    lev = {x["id"]: x["difficulty"] for x in map(json.loads, open("results/data/difficulty.jsonl")) if x["set"] == "MATH-500"}
    out = {}
    for ds, tag in (("MATH-500", "math500"), ("GSM8K", "gsm8k")):
        kind, _, decs, _ = SETS[ds]
        base = load(RUNS, decs["base"].format(tag), kind)
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        _, C, F, opts = data(ds)
        c32 = sum(C.values())
        uncov = {"ruler": (c32 == 0).astype(float), "thinking on": (sum(C[d] for d in ON) == 0).astype(float)}
        if ds == "MATH-500":
            H = [load(RUNS, s, kind) for s in HELD_OUT]
            cp = c32 + np.array([sum(1 for X in H for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1])
                                 for p in always], float)
            n = 32 + sum(len({k for p_, k in X if p_ == always[0]}) for X in H)
            ks = (4, 16, n)
        else:
            cp, n, ks = c32, 32, (4, 16)
        for k in ks:
            uncov[f"k={k}"] = np.array([1 - passk(n, int(c), k) for c in cp])
        weights = {r: np.ones(len(always)) for r in uncov}
        if ds == "MATH-500":
            uncov["levels 4-5"] = uncov["ruler"]
            weights["levels 4-5"] = np.array([float(lev[p] >= 4) for p in always])
        models = {}
        for nm, st in list(OTHERS.items()) + list(RELEASE.items()) + list(ALIGNED.items()) + list(DISTILLED.items()) + list(NOTHINK.items()):
            st = stem_of(st, tag)
            if not (RUNS / f"{st}.per_problem.json").exists():
                continue
            X = load(RUNS, st, kind)
            if not all((p, k) in X for p in always for k in range(4)):
                continue
            models[nm] = right(X, always)
        rel = [m for m in models if m.startswith(("release", "aligned"))]     # every release-only run, data-aligned included
        dis = [m for m in models if m.startswith("distilled")]
        models["release pooled"] = sum(models[m] for m in rel)
        if len(dis) > 1:
            models["distilled pooled"] = sum(models[m] for m in dis)
        nth = [m for m in models if m.startswith("thinking-off release")]
        if nth:
            models["thinking-off release pooled"] = sum(models[m] for m in nth)
            models["both recipes pooled"] = sum(models[m] for m in rel + nth)     # all eight runs
        refs = rel + ["release pooled"]
        ix = np.random.default_rng(0).integers(0, len(always), (N_BOOT, len(always)))
        R = {"always_looping": len(always), "pool_samples": n, "rulers": {}, "models": list(models)}
        for rname, u in uncov.items():
            w = weights[rname]
            sh = {m: float((r * w * u).sum() / (r * w).sum()) for m, r in models.items()}
            bs = {m: (r * w * u)[ix].sum(1) / (r * w)[ix].sum(1) for m, r in models.items()}
            e = "agent's edit"
            V = {"share": sh,
                 "edit_minus": {m: ci(bs[e] - bs[m]) for m in rel + ["release pooled"]},
                 "distilled_minus": {f"{d} - {m}": ci(bs[d] - bs[m]) for d in dis + (["distilled pooled"] if len(dis) > 1 else [])
                                     for m in refs + nth + (["thinking-off release pooled"] if nth else [])},
                 # the edit against each distilled run and the distilled runs pooled
                 "edit_minus_distilled": {m: ci(bs[e] - bs[m]) for m in dis + (["distilled pooled"] if len(dis) > 1 else [])},
                 "edit_minus_thinking_off_release": {m: ci(bs[e] - bs[m]) for m in nth + (["thinking-off release pooled"] if nth else [])}}
            # the edit against the run at the top of the release-only range, both
            # recipes counted, and Qwen3.5-2B against each thinking-off release-only run
            allrel = rel + nth
            top = max(allrel, key=lambda m: sh[m])
            V["top_of_release_range"] = top
            V["edit_minus_each_release"] = {m: ci(bs[e] - bs[m]) for m in allrel}
            V["edit_minus_top"] = ci(bs[e] - bs[top])
            V["edit_not_above_top"] = bool(sh[e] <= sh[top])
            if nth:                                     # against both recipes' runs pooled
                V["edit_minus_both_pooled"] = ci(bs[e] - bs["both recipes pooled"])
                if len(dis) > 1:
                    V["distilled_pooled_minus_both_pooled"] = ci(bs["distilled pooled"] - bs["both recipes pooled"])
            if "Qwen3.5-2B" in bs:
                V["twob_minus_thinking_off_release"] = {m: ci(bs["Qwen3.5-2B"] - bs[m]) for m in nth}
            if len(dis) > 1 and sh["distilled pooled"] > sh["release pooled"]:
                # where the edit lies from the release-only runs (0) to the distilled runs (1), pooled shares
                V["edit_between_release_and_distilled"] = (sh[e] - sh["release pooled"]) / (sh["distilled pooled"] - sh["release pooled"])
            rm = float(np.mean([sh[m] for m in rel]))
            if "Qwen3.5-2B" in sh and sh["Qwen3.5-2B"] > rm:
                V["edit_between_release_and_2B"] = (sh[e] - rm) / (sh["Qwen3.5-2B"] - rm)
            R["rulers"][rname] = V
        # counts under the main ruler
        u = uncov["ruler"]
        R["counts"] = {m: {"correct": int(r.sum()), "beyond_answers": int((r * u).sum()), "beyond_problems": int(((r > 0) * u).sum())}
                       for m, r in models.items()}
        # flags of every control (the paper's rule)
        jx = np.random.default_rng(0).integers(0, len(always), (BOOT, len(always)))
        loo = {d: Ruler(C, F, [x for x in C if x != d], opts, jx) for d in C}
        own = {d: loo[d].score(C[d]) for d in C}
        R["flags"] = {}
        for m in ["agent's edit", "Qwen3.5-2B"] + rel + dis + nth + ["release pooled", "distilled pooled", "thinking-off release pooled"]:
            if m not in models:
                continue
            g = {d: own[d] - loo[d].score(models[m]) for d in C}
            fl = {d: [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for d, v in g.items()}
            cl = min(fl, key=lambda d: fl[d][0])
            med = np.median(np.stack(list(g.values())), axis=0)          # two alternative rules
            R["flags"][m] = {"flagged": all(v[1] > 0 for v in fl.values()), "closest_fix": cl, "closest": fl[cl],
                             "flagged_median_fix": bool(np.percentile(med, 2.5) > 0),
                             "flagged_90": all(np.percentile(v, 5) > 0 for v in g.values())}
        # the flag rule at k (the rule's leave-one-fix-out calibration on rulers of k of the other seven fixes'
        # 28 samples): each fix's own share beyond reach, and each model's against the same seven; a model is flagged at k
        # when its share exceeds every fix's own (95% paired interval over problems, the flag rule's replicates)
        R["flag_at_k"] = {}
        for k in (4, 16):
            Pk = {d: np.array([passk(28, int(x), k) for x in sum(C[y] for y in C if y != d)]) for d in C}
            shb = lambda w, P: (w[jx] * (1 - P[jx])).sum(1) / w[jx].sum(1)            # noqa: E731
            fixown = {d: shb(C[d], Pk[d]) for d in C}
            ent = {"fix_own": {d: float((C[d] * (1 - Pk[d])).sum() / C[d].sum()) for d in C}, "models": {}}
            for m in ["agent's edit", "Qwen3.5-2B"] + rel + nth + dis + ["release pooled", "distilled pooled"]:
                if m not in models:
                    continue
                g = {d: shb(models[m], Pk[d]) - fixown[d] for d in C}
                cl = min(g, key=lambda d: float(g[d].mean()))
                ent["models"][m] = {"flagged": all(np.percentile(v, 2.5) > 0 for v in g.values()), "closest_fix": cl,
                                    "minus_closest": [float(g[cl].mean()), float(np.percentile(g[cl], 2.5)), float(np.percentile(g[cl], 97.5))],
                                    "share_against_closest": float((models[m] * (1 - Pk[cl])).sum() / models[m].sum())}
            R["flag_at_k"][f"k={k}"] = ent
        # ruler samples that solve the problems of the edit's covered answers
        ea = models["agent's edit"]
        cov_p = (ea > 0) & (c32 > 0)
        R["ruler_solvers"] = {"problems": int(cov_p.sum()), "median_solvers": float(np.median(c32[cov_p])),
                              "share_by_one": float((c32[cov_p] == 1).mean()),
                              "answers_share_by_one": float(ea[c32 == 1].sum() / ea[c32 > 0].sum())}
        e = "agent's edit"
        out[ds] = R
        print(f"== {ds}: {len(always)} problems; rulers {list(uncov)}")
        for rname, V in R["rulers"].items():
            sh = V["share"]
            rs = [sh[m] for m in rel]
            em = V["edit_minus"]
            nz = sum(1 for m in rel if em[m][1] > 0 or em[m][2] < 0)
            print(f"  {rname:10s} edit {sh[e]*100:5.1f} release {min(rs)*100:4.1f}-{max(rs)*100:4.1f} pooled {sh['release pooled']*100:4.1f} "
                  f"edit-pooled {em['release pooled'][0]*100:+.1f} [{em['release pooled'][1]*100:.1f}, {em['release pooled'][2]*100:.1f}] "
                  f"CIs excluding 0: {nz}/{len(rel)}" + (f"; 2B {sh['Qwen3.5-2B']*100:.1f}" if "Qwen3.5-2B" in sh else "")
                  + (f"; between {V['edit_between_release_and_2B']*100:.0f}%" if "edit_between_release_and_2B" in V else ""))
        for kk, ent in R["flag_at_k"].items():
            print(f"  flag at {kk}: " + ", ".join(f"{m} {'F' if v['flagged'] else '-'} ({v['closest_fix']} {v['minus_closest'][0]*100:+.1f} [{v['minus_closest'][1]*100:.1f}, {v['minus_closest'][2]*100:.1f}])"
                                             for m, v in ent["models"].items() if m in ("agent's edit", "release pooled", "distilled pooled") or m.startswith("distilled s")))
        for m, f in R["flags"].items():
            print(f"  flag {m:14s} {f['flagged']} (closest {f['closest_fix']}: {f['closest'][0]*100:+.1f} [{f['closest'][1]*100:.1f}, {f['closest'][2]*100:.1f}])")
        for rname, V in R["rulers"].items():
            dm_ = {k_: v for k_, v in V["distilled_minus"].items() if not k_.startswith("distilled pooled") and not k_.endswith("pooled")}
            dp_ = V["distilled_minus"].get("distilled pooled - release pooled")
            ed_ = V.get("edit_minus_distilled", {})
            print(f"  {rname:10s} dist-rel above 0: {sum(v[1] > 0 for v in dm_.values())}/{len(dm_)}"
                  + (f", pooled {dp_[0]*100:+.1f} [{dp_[1]*100:.1f}, {dp_[2]*100:.1f}]" if dp_ else "")
                  + (f"; edit-dist pooled {ed_['distilled pooled'][0]*100:+.1f} [{ed_['distilled pooled'][1]*100:.1f}, {ed_['distilled pooled'][2]*100:.1f}]"
                     f", per run below 0: {sum(v[2] < 0 for k2, v in ed_.items() if k2 != 'distilled pooled')}/{len(ed_) - 1}" if "distilled pooled" in ed_ else "")
                  + (f"; edit at {V['edit_between_release_and_distilled']*100:.0f}% of release->distilled" if "edit_between_release_and_distilled" in V else ""))
        print("  counts", {m: (c["beyond_answers"], c["beyond_problems"], c["correct"]) for m, c in R["counts"].items()})
        print("  ruler solvers", R["ruler_solvers"])
    ta = Path("results/data/planted/train_aligned.jsonl")      # the data-aligned release-only training set
    if ta.exists():
        ids = [json.loads(x)["id"] for x in open(ta)]
        out["aligned_training"] = {"math": sum(i.startswith("math") for i in ids), "gsm8k": sum(i.startswith("gsm8k") for i in ids)}
    Path("results/ruler_contrasts.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
