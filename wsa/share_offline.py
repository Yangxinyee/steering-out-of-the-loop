"""Offline analyses of the beyond-reach share (CPU, existing outputs).

On the 0.8B's always-looping problems (MATH-500 426, GSM8K 934), for each model, the share of its correct answers
(finished and right, 4 samples) whose problem the unedited 0.8B does not solve:
- against the number of unedited samples: the ruler's 32 (eight fixes) and, on MATH-500, the 25 samples of the seven
  held-out base decodings (wsa.planted.HELD_OUT: six with 4 samples, the 81,920-token run with 1), pooled to 57;
  the unbiased pass@k estimator over the pool at k = 1 ... 57 (GSM8K: the ruler only, k up to 32);
- on MATH-500 levels 4-5 only (results/data/difficulty.jsonl);
- against the thinking-on ruler (the six fixes that keep thinking on, 24 samples);
- the edit's beyond-reach problems on MATH-500: how many of its 4 samples solve each, and their levels;
- on the samples (same problem and index) the edit and each fix both finish: the share of all samples, and the
  edit's accuracy minus the fix's by MATH level;
- the release-only fine-tunes (seed 0: planted/n0; seeds 1-3: planted/s<k>, where present): shares, their range, the
  edit minus each seed (paired, 10,000 bootstrap replicates over problems), and their beyond-reach answers on the
  problems left unplanted at the largest dose.

    python -m wsa.share_offline        (writes results/share_offline.json)
"""
import json
from math import comb
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_power import data
from wsa.planted import HELD_OUT
from wsa.rescue import load

RUNS = Path("results/runs")
N_BOOT = 10000
ON = ("t1", "bf8k", "loop", "eot_bias", "rep_penalty", "prompt")
SEEDS = {"seed 0": "planted/n0/think35_{}_always", **{f"seed {k}": f"planted/s{k}/think35_{{}}_always" for k in (1, 2, 3)}}
OTHERS = {"agent's edit": "edit_authors/think35_{}", "distilled 0.8B": {"math500": "sft_ref3/eval/think35_math500",
                                                                      "gsm8k": "sft_ref3/eval/think35_gsm8k_always"},
          "Qwen3.5-2B": "c2b/base/think35_{}", "Qwen3.5-4B": "scale/qwen35_4b/think35_{}_always",
          "Qwen3.5-9B": "scale/qwen35_9b/think35_{}_always"}


def passk(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def stem_of(v, tag):
    return v[tag] if isinstance(v, dict) else v.format(tag)


def right(X, probs):
    return np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1]) for p in probs], float)


def share(r, beyond, ix=None):
    if ix is None:
        return float((r * beyond).sum() / r.sum())
    return (r * beyond)[ix].sum(1) / r[ix].sum(1)


def main():
    lev = {x["id"]: x["difficulty"] for x in map(json.loads, open("results/data/difficulty.jsonl")) if x["set"] == "MATH-500"}
    sets_json = json.load(open("results/data/planted/sets.json"))
    out = {}
    for ds, tag in (("MATH-500", "math500"), ("GSM8K", "gsm8k")):
        kind, _, decs, _ = SETS[ds]
        base = load(RUNS, decs["base"].format(tag), kind)
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        _, C, F, _ = data(ds)
        c32 = sum(C.values())
        beyond = (c32 == 0).astype(float)
        beyond_on = (sum(C[d] for d in ON) == 0).astype(float)
        models = {}
        for nm, st in list(SEEDS.items()) + list(OTHERS.items()):
            st = stem_of(st, tag)
            if not (RUNS / f"{st}.per_problem.json").exists():
                continue
            X = load(RUNS, st, kind)
            if not all((p, k) in X for p in always for k in range(4)):
                print(f"{ds} {nm}: incomplete, skipped")
                continue
            models[nm] = right(X, always)
        ix = np.random.default_rng(0).integers(0, len(always), (N_BOOT, len(always)))
        R = {"always_looping": len(always), "models": {}}
        if ds == "MATH-500":                       # the pool of the ruler and the held-out decodings
            H = [load(RUNS, s, kind) for s in HELD_OUT]
            ch = np.array([sum(1 for X in H for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1])
                           for p in always], float)
            nh = np.array([sum(1 for X in H for k in range(4) if (p, k) in X) for p in always])
            n_pool = 32 + nh
            assert len(set(n_pool)) == 1, set(n_pool)
            n = int(n_pool[0])
            pool_c = c32 + ch
            ks = [1, 2, 4, 8, 16, 32, n]
            R["pool_samples"], R["ks"] = n, ks
            R["beyond_reach_problems_pool"] = int((pool_c == 0).sum())
            lv = np.array([lev[p] for p in always])
            hard = lv >= 4
            R["levels_4_5_problems"] = int(hard.sum())
        else:
            ks = [1, 2, 4, 8, 16, 32]
            R["ks"] = ks
        for nm, r in models.items():
            v = {"correct_answers": int(r.sum()), "share": [share(r, beyond)] + list(np.percentile(share(r, beyond, ix), [2.5, 97.5])),
                 "share_thinking_on": share(r, beyond_on)}
            src_c, src_n = (pool_c, n) if ds == "MATH-500" else (c32, 32)
            v["share_at_k"] = {str(k): 1 - float(sum(rr * passk(src_n, int(cc), k) for rr, cc in zip(r, src_c)) / r.sum())
                               for k in ks}
            if ds == "MATH-500":
                rh = r * hard
                v["levels_4_5"] = {"correct_answers": int(rh.sum()), "share": share(rh, beyond) if rh.sum() else None}
                top = set(sets_json["planted"]["50"])
                left = np.array([p not in top for p in always])
                v["beyond_answers_on_unplanted_at_top_dose"] = int((r * beyond * left).sum())
            if nm != "agent's edit" and "agent's edit" in models:
                e = models["agent's edit"]
                d = share(e, beyond, ix) - share(r, beyond, ix)
                v["edit_minus_model"] = [share(e, beyond) - share(r, beyond), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            R["models"][nm] = v
        seeds = [nm for nm in SEEDS if nm in R["models"]]
        if seeds:
            sh = [R["models"][s]["share"][0] for s in seeds]
            R["seeds"] = {"n": len(seeds), "lo": min(sh), "hi": max(sh), "names": seeds}
        e = models["agent's edit"]
        if ds == "MATH-500":                       # the edit's beyond-reach problems
            bp = [(p, int(rr), int(lev[p])) for p, rr, b in zip(always, e, beyond) if b and rr > 0]
            R["edit_beyond"] = {"problems": len(bp), "answers": int(sum(x[1] for x in bp)),
                                "solved_by_2_or_more_samples": sum(1 for x in bp if x[1] >= 2),
                                "levels": {str(L): sum(1 for x in bp if x[2] == L) for L in range(1, 6)},
                                "list": bp}
        # both finish, edit against each fix, share of samples and by level
        E = load(RUNS, OTHERS["agent's edit"].format(tag), kind)
        fixes = {k: load(RUNS, v.format(tag), kind) for k, v in decs.items() if k != "base"}
        probs = sorted({p for p, _ in E})
        R["both_finish"] = {}
        for k, X in fixes.items():
            keys = [key for key in E if key in X and E[key][1] and X[key][1]]
            row = {"share_of_samples": len(keys) / len(E)}
            if ds == "MATH-500":
                row["by_level"] = {}
                for L in range(1, 6):
                    kk = [key for key in keys if lev[key[0]] == L]
                    if kk:
                        row["by_level"][str(L)] = {"samples": len(kk), "edit": float(np.mean([E[x][0] for x in kk])),
                                                   "fix": float(np.mean([X[x][0] for x in kk]))}
            R["both_finish"][k] = row
        out[ds] = R
        print(f"== {ds}: {len(always)} always-looping" + (f"; pool {R['pool_samples']} samples, {R['beyond_reach_problems_pool']} problems beyond it" if ds == "MATH-500" else ""))
        for nm, v in R["models"].items():
            s = v["share"]; d = v.get("edit_minus_model")
            print(f"   {nm:16s} {v['correct_answers']:5d}: beyond {s[0]*100:5.2f} [{s[1]*100:.2f}, {s[2]*100:.2f}], thinking-on ruler "
                  f"{v['share_thinking_on']*100:5.1f}; at k " + " ".join(f"{k}:{x*100:.1f}" for k, x in v["share_at_k"].items())
                  + (f"; L4-5 {v['levels_4_5']['share']*100:.1f} ({v['levels_4_5']['correct_answers']})" if v.get("levels_4_5", {}).get("share") is not None else "")
                  + (f"; edit-it {d[0]*100:+.2f} [{d[1]*100:.2f}, {d[2]*100:.2f}]" if d else "")
                  + (f"; unplanted-at-50 beyond answers {v['beyond_answers_on_unplanted_at_top_dose']}" if "beyond_answers_on_unplanted_at_top_dose" in v else ""))
        if "edit_beyond" in R:
            eb = R["edit_beyond"]
            print(f"   edit beyond reach: {eb['answers']} answers on {eb['problems']} problems, {eb['solved_by_2_or_more_samples']} solved by 2+ samples, levels {eb['levels']}")
        for k, v in R["both_finish"].items():
            print(f"   both finish with {k:12s} {v['share_of_samples']*100:5.1f}%" + ("  by level " + " ".join(
                f"L{L}:{x['edit']*100:.0f}/{x['fix']*100:.0f}(n{x['samples']})" for L, x in v.get("by_level", {}).items()) if "by_level" in v else ""))
    Path("results/share_offline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
