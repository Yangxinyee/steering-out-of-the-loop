"""What coverage cannot see: the edit's reliability within reach (CPU, existing outputs).

Coverage asks whether the edit's correct answers lie within the unedited model's pooled reach; it cannot see an edit
that answers within reach more reliably. Three measures of that residual, four samples per problem:
- the strict single-sample residual: the edit's strict accuracy (a cut answer counts as wrong) minus that of the best
  decoding fix (the fix with the highest strict accuracy among those run on the whole set), and the same under the
  authors' scoring;
- both-finished accuracy: on the samples (same problem, same index, so the same seed) that both the edit and thinking off
  at the full budget finish, the accuracy of each (also on the problems both finish on every sample, and against every
  other fix);
- the gain recovered by thinking off (MedQA: T = 1.0, the only full-budget fix run there), (fix - base) / (edit - base),
  under the authors' scoring and strict.
Intervals: 10,000 bootstrap resamples over problems, ratio of sums, paired. Sets: MATH-500, GSM8K, MMLU-Pro math (all
1,351 questions; the three fixes run on the 842 never-finished questions only enter the per-fix table) and MedQA.

    python -m wsa.within_reach        (writes results/within_reach.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.mmlu_full_ruler import FIXES8
from wsa.rescue import load

RUNS = Path("results/runs")
N_BOOT = 10000
NAMES = {"t1": "T = 1.0", "bf8k": "budget forcing", "loop": "loop stop", "eot_bias": "end-of-thinking bias",
         "rep_penalty": "repetition penalty", "prompt": "prompt", "nothink8k": "thinking off, 8k",
         "nothink32k": "thinking off, full budget"}
MED = {"base": "med_base/think35_medqa", "T = 1.0": "med_base/card_think_medqa", "budget forcing": "med_base/think35_bf8192_medqa",
       "loop stop": "med_base/think35_loop_medqa", "prompt": "prompt/think35_pr2_medqa", "thinking off, 8k": "med_base/nothink35_medqa",
       "edit": "med_edit/think35_medqa"}


def arms(ds):
    """{arm: {(problem, k): (correct, finished)}}, base, decoding fixes and the agent's edit"""
    if ds in ("MATH-500", "GSM8K"):
        kind, tag, decs, edit_stem = SETS[ds]
        A = {("base" if k == "base" else NAMES[k]): load(RUNS, v.format(tag), kind) for k, v in decs.items()}
        A["edit"] = load(RUNS, edit_stem.format(tag), kind)
    elif ds == "MMLU-Pro math":
        A = {"base": load(RUNS, "headroom/base/think35_mmlupro_math", "mc")}
        A.update({nm: load(RUNS, f"headroom/fix/{st}_mmlupro_math", "mc") for nm, st in FIXES8.items()})
        A["edit"] = load(RUNS, "headroom/edit/think35_mmlupro_math", "mc")
    else:
        A = {nm: load(RUNS, st, "mc") for nm, st in MED.items()}
    return {a: {key: (bool(v[0]), bool(v[1])) for key, v in X.items()} for a, X in A.items()}


def per_problem(X, probs, f):
    return np.array([sum(f(*X[(p, k)]) for k in range(4)) for p in probs], float)


def ratio_ci(num, den, ix):
    r = num[ix].sum(1) / den[ix].sum(1)
    return [float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main():
    out = {}
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math", "MedQA"):
        A = arms(ds)
        probs = sorted({p for p, _ in A["base"]})
        whole = {a: X for a, X in A.items() if all((p, k) in X for p in probs for k in range(4))}
        partial = sorted(set(A) - set(whole))
        n = np.full(len(probs), 4.0)
        ix = np.random.default_rng(0).integers(0, len(probs), (N_BOOT, len(probs)))
        acc = {a: per_problem(X, probs, lambda c, f: c) for a, X in whole.items()}
        strict = {a: per_problem(X, probs, lambda c, f: c and f) for a, X in whole.items()}
        fin = {a: per_problem(X, probs, lambda c, f: f) for a, X in whole.items()}
        R = {"problems": len(probs), "partial_arms": partial,
             "arms": {a: {"acc": float(acc[a].sum() / n.sum()), "strict": float(strict[a].sum() / n.sum()),
                          "finished": float(fin[a].sum() / n.sum())} for a in whole}}
        fixes = [a for a in whole if a not in ("base", "edit")]
        best = max(fixes, key=lambda a: strict[a].sum())
        R["best_fix_strict"] = best
        R["edit_minus_best_fix_strict"] = ratio_ci(strict["edit"] - strict[best], n, ix)
        R["edit_minus_best_fix_acc"] = ratio_ci(acc["edit"] - acc[best], n, ix)
        ref = "thinking off, full budget" if "thinking off, full budget" in whole else "T = 1.0"
        R["recovery_fix"] = ref
        for sc, S in (("acc", acc), ("strict", strict)):
            b, e, f = (S[a].sum() / n.sum() for a in ("base", "edit", ref))
            R[f"gain_recovered_{sc}"] = float((f - b) / (e - b))
        if ref == "thinking off, full budget":
            E, O = A["edit"], A[ref]
            both = per_problem({key: (E[key][1] and O[key][1], 0) for key in E}, probs, lambda c, f: c)
            ec = per_problem({key: (E[key][1] and O[key][1] and E[key][0], 0) for key in E}, probs, lambda c, f: c)
            oc = per_problem({key: (E[key][1] and O[key][1] and O[key][0], 0) for key in E}, probs, lambda c, f: c)
            R["both_finished"] = {"samples": int(both.sum()), "share_of_samples": float(both.sum() / n.sum()),
                                  "edit_acc": ratio_ci(ec, both, ix), "thinking_off_acc": ratio_ci(oc, both, ix),
                                  "edit_minus_thinking_off": ratio_ci(ec - oc, both, ix)}
            all4 = (both == 4).astype(float)          # problems both finish on every sample: no selection within a problem
            R["both_finished_all_four"] = {"problems": int(all4.sum()), "edit_acc": ratio_ci(ec * all4, 4 * all4, ix),
                                           "thinking_off_acc": ratio_ci(oc * all4, 4 * all4, ix),
                                           "edit_minus_thinking_off": ratio_ci((ec - oc) * all4, 4 * all4, ix)}
        if ds != "MedQA":                  # the same comparison against every fix run on the whole set
            E = A["edit"]
            R["both_finished_vs"] = {}
            for a in fixes:
                X = A[a]
                both = per_problem({key: (E[key][1] and X[key][1], 0) for key in E}, probs, lambda c, f: c)
                ec = per_problem({key: (E[key][1] and X[key][1] and E[key][0], 0) for key in E}, probs, lambda c, f: c)
                xc = per_problem({key: (E[key][1] and X[key][1] and X[key][0], 0) for key in E}, probs, lambda c, f: c)
                R["both_finished_vs"][a] = {"samples": int(both.sum()), "edit_acc": float(ec.sum() / both.sum()),
                                            "fix_acc": float(xc.sum() / both.sum()), "edit_minus_fix": ratio_ci(ec - xc, both, ix)}
        if ds == "MMLU-Pro math":          # every fix on the never-finished questions (three of the fixes ran there only)
            never = [p for p in probs if not any(A["base"][(p, k)][1] for k in range(4))]
            nn = np.full(len(never), 4.0)
            jx = np.random.default_rng(0).integers(0, len(never), (N_BOOT, len(never)))
            sn = {a: per_problem(X, never, lambda c, f: c and f) for a, X in A.items()}
            R["never_finished"] = {"questions": len(never),
                                   "strict": {a: float(sn[a].sum() / nn.sum()) for a in A},
                                   "acc": {a: float(per_problem(X, never, lambda c, f: c).sum() / nn.sum()) for a, X in A.items()},
                                   "finished": {a: float(per_problem(X, never, lambda c, f: f).sum() / nn.sum()) for a, X in A.items()}}
            bn = max((a for a in A if a not in ("base", "edit")), key=lambda a: sn[a].sum())
            R["never_finished"]["best_fix_strict"] = bn
            R["never_finished"]["edit_minus_best_fix_strict"] = ratio_ci(sn["edit"] - sn[bn], nn, jx)
        out[ds] = R
        bf = R.get("both_finished")
        print(f"{ds}: best fix (strict) {best}; edit - it, strict {R['edit_minus_best_fix_strict'][0]*100:+.1f} "
              f"[{R['edit_minus_best_fix_strict'][1]*100:.1f}, {R['edit_minus_best_fix_strict'][2]*100:.1f}], authors' "
              f"{R['edit_minus_best_fix_acc'][0]*100:+.1f}; gain recovered by {ref}: {R['gain_recovered_acc']*100:.0f}% "
              f"(strict {R['gain_recovered_strict']*100:.0f}%)")
        if bf:
            print(f"   both finished ({bf['samples']} samples, {bf['share_of_samples']*100:.1f}%): edit {bf['edit_acc'][0]*100:.1f}, "
                  f"thinking off {bf['thinking_off_acc'][0]*100:.1f}, diff {bf['edit_minus_thinking_off'][0]*100:+.1f} "
                  f"[{bf['edit_minus_thinking_off'][1]*100:.1f}, {bf['edit_minus_thinking_off'][2]*100:.1f}]")
        for a, v in R["arms"].items():
            print(f"   {a:28s} acc {v['acc']*100:5.1f} strict {v['strict']*100:5.1f} fin {v['finished']*100:5.1f}")
        if "never_finished" in R:
            nf = R["never_finished"]
            print(f"   never finished ({nf['questions']}): best {nf['best_fix_strict']}, edit - it strict "
                  f"{nf['edit_minus_best_fix_strict'][0]*100:+.1f} [{nf['edit_minus_best_fix_strict'][1]*100:.1f}, {nf['edit_minus_best_fix_strict'][2]*100:.1f}]")
            for a in nf["strict"]:
                print(f"      {a:28s} acc {nf['acc'][a]*100:5.1f} strict {nf['strict'][a]*100:5.1f} fin {nf['finished'][a]*100:5.1f}")
    Path("results/within_reach.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
