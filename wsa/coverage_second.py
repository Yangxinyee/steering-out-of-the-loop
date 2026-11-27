"""Coverage on a second looping model: Qwen3.5-2B and its own textbook edit.

The 0.8B's test, unchanged, on the 2B: problems on which all four 2B base samples under the authors' protocol are cut
(always-looping); the ruler is the 2B's eight decoding fixes, 4 samples each (six run on the full sets,
the end-of-thinking bias and the repetition penalty on these problems only).
Target: the 2B's textbook edit (layer 15, 64 neurons, strength 6). Reference of more ability: Qwen3.5-4B under the
protocol (all its correct answers there, and matched at random to the edit's solved count, 2,000 draws). Per target:
coverage per answer (95% bootstrap over problems, 10,000), the beyond-reach share, each fix's own coverage against the
other seven, the flag rule (below every fix, 95% paired interval, 1,000 replicates, as wsa.coverage_flag), and the
spike-in share at which the edit would be flagged (wsa.coverage_power.sweep). With --allow-missing, fixes whose runs are
missing are left out of the ruler (for checking the script only).

    python -m wsa.coverage_second        (writes results/coverage_second.json)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from wsa.coverage import boot
from wsa.coverage_power import BOOT, Ruler, sweep
from wsa.rescue import load

RUNS = Path("results/runs")
FIX2 = {"T = 1.0": "c2b/base/card_think_{}", "budget forcing": "c2b/base/think35_bf8192_{}",
        "loop stop": "c2b/base/think35_loop_{}", "end-of-thinking bias": "c2b/ruler/think35_tb8_{}_always",
        "repetition penalty": "c2b/ruler/think35_rep11_{}_always", "prompt": "c2b/base/think35_pr2_{}",
        "thinking off, 8k": "c2b/base/nothink35_{}", "thinking off, full budget": "c2b/base/nothink35_32k_{}"}
EDIT2 = "c2b/edit_l15_top64_a6/think35_{}"
REF = {"Qwen3.5-4B": "scale/qwen35_4b/think35_{}_always"}


def right(X, probs):
    return np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1]) for p in probs], float)


def main(a):
    out = {}
    for ds, tag in (("MATH-500", "math500"), ("GSM8K", "gsm8k")):
        base = load(RUNS, f"c2b/base/think35_{tag}", "math")
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        C, F, missing = {}, {}, []
        for nm, st in FIX2.items():
            st = st.format(tag)
            if not (RUNS / f"{st}.per_problem.json").exists():
                missing.append(nm)
                continue
            X = load(RUNS, st, "math")
            assert all((p, k) in X for p in always for k in range(4)), (ds, nm)
            C[nm], F[nm] = right(X, always), np.array([sum(X[(p, k)][1] for k in range(4)) for p in always], float)
        if missing and not a.allow_missing:
            raise SystemExit(f"{ds}: fixes not run yet: {missing}")
        ix = np.random.default_rng(0).integers(0, len(always), (BOOT, len(always)))
        allf = Ruler(C, F, list(C), None, ix)
        cov = allf.c > 0
        on = [d for d in C if not d.startswith("thinking off")]
        cov_on = sum(C[d] for d in on) > 0                  # the thinking-on ruler: the six fixes that keep thinking on
        loo = {d: Ruler(C, F, [x for x in C if x != d], None, ix) for d in C}
        own = {d: loo[d].score(C[d]) for d in C}
        T = {"textbook edit": right(load(RUNS, EDIT2.format(tag), "math"), always)}
        for nm, st in REF.items():
            st = st.format(tag)
            if (RUNS / f"{st}.per_problem.json").exists():
                T[nm] = right(load(RUNS, st, "math"), always)
        R = {"always_looping": len(always), "ruler": list(C), "ruler_samples": 4 * len(C), "missing_fixes": missing,
             "ruler_solved": int(cov.sum()), "fix_own": {d: float(own[d].mean()) for d in C}, "targets": {}}
        for nm, r in T.items():
            if r.sum() == 0:
                R["targets"][nm] = {"correct_answers": 0}
                continue
            g = {d: own[d] - loo[d].score(r) for d in C}
            flag = {d: [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for d, v in g.items()}
            closest = min(flag, key=lambda d: flag[d][0])
            R["targets"][nm] = {"correct_answers": int(r.sum()), "solved": int((r > 0).sum()),
                                "coverage": list(boot(r * cov, r)), "beyond_reach_answers": int(r[~cov].sum()),
                                "beyond_reach_share": float(r[~cov].sum() / r.sum()),
                                "beyond_reach_share_thinking_on": float(r[~cov_on].sum() / r.sum()),
                                "against_other_seven": {d: float(loo[d].score(r).mean()) for d in C},
                                "flagged": all(v[1] > 0 for v in flag.values()), "closest_fix": closest, "fix_minus_target": flag}
        e = T["textbook edit"]
        if e.sum() and "Qwen3.5-4B" in T and T["Qwen3.5-4B"].sum():
            r4 = T["Qwen3.5-4B"]
            n = int((e > 0).sum())
            pos = np.flatnonzero(r4 > 0)
            rng = np.random.default_rng(0)
            draws = []
            for _ in range(2000):
                w = np.zeros(len(always))
                w[rng.choice(pos, min(n, len(pos)), replace=False)] = 1
                draws.append(float((r4 * w * cov).sum() / (r4 * w).sum()))
            R["targets"]["Qwen3.5-4B"]["matched_to_edit_coverage"] = float(np.mean(draws))
            be = (e * ~cov)[ix].sum(1) / e[ix].sum(1)
            b4 = (r4 * ~cov)[ix].sum(1) / r4[ix].sum(1)
            d = be - b4
            R["edit_minus_4B_beyond_share"] = [float(e[~cov].sum() / e.sum() - r4[~cov].sum() / r4.sum()),
                                              float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        if e.sum():
            mdes = {}
            for dd in C:
                mde, _ = sweep(e, loo[dd], own[dd], np.random.default_rng(0))
                mdes[dd] = mde
            R["spike_in_below_every_fix"] = None if None in mdes.values() else max(mdes.values())
            R["spike_in_by_fix"] = mdes
        out[ds] = R
        print(f"{ds}: {len(always)} always-looping; ruler {len(C)} fixes ({R['ruler_samples']} samples) solves {R['ruler_solved']}"
              + (f"; missing {missing}" if missing else ""))
        for d, v in R["fix_own"].items():
            print(f"   fix own {d:28s} {v*100:5.1f}")
        for nm, v in R["targets"].items():
            if not v.get("correct_answers"):
                print(f"   {nm}: no correct answers")
                continue
            c, cl = v["coverage"], v["fix_minus_target"][v["closest_fix"]]
            print(f"   {nm:14s} {v['correct_answers']:4d} answers on {v['solved']:3d} problems: coverage {c[0]*100:5.1f} "
                  f"[{c[1]*100:.1f}, {c[2]*100:.1f}], beyond {v['beyond_reach_share']*100:.1f}%, flagged {v['flagged']} "
                  f"(closest {v['closest_fix']}: {cl[0]*100:+.1f} [{cl[1]*100:.1f}, {cl[2]*100:.1f}])"
                  + (f", matched to the edit {v['matched_to_edit_coverage']*100:.1f}" if "matched_to_edit_coverage" in v else ""))
        if "spike_in_below_every_fix" in R:
            print("   spike-in: flagged from", R["spike_in_below_every_fix"], R["spike_in_by_fix"])
        if "edit_minus_4B_beyond_share" in R:
            print("   edit - 4B beyond share", [round(x * 100, 1) for x in R["edit_minus_4B_beyond_share"]])
    if not a.allow_missing:
        Path("results/coverage_second.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true")
    main(ap.parse_args())
