"""The beyond-reach reading anchored on decoding-only references (CPU, existing outputs).

Each model's own 32 samples on the problems beyond the decoding reach (results/own32.json, wsa.own32) are read against
the two references that only decode (results/decoding_refs.json, wsa.decoding_refs): the unedited model sampled again (four new
samples under each of the eight fixes) and the unedited model with thinking off at the full budget (32 further
samples), each model's samples matched to the reference's finished samples per problem; and against the own-answer
fine-tunes pooled (32 samples each, unmatched). For a target (the agent's edit, or the distilled runs pooled as the
positive control):
  adds     every one of the three intervals lies above zero;
  below    the interval against some decoding-only reference lies below zero (decoding alone solves more beyond reach);
  bound    otherwise: an addition up to the smallest upper end against the decoding-only references is not excluded.
Per measure: strict (primary), loose (cut samples count) and, on MMLU-Pro math, the chance-corrected count (primary
there, "strict"), the binomial test and the fixed-k count.

Also: the detection limit of each contrast (80% power at the 5% level, two-sided, the standard error taken from the
95% bootstrap interval's width), and on MATH-500 the paired problem counts behind the edit-minus-own-answer contrast
(problems only the edit solves, only the run solves, both), per own-answer run.

    python -m wsa.reanchor        (writes results/reanchor.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.own32 import NAME, REL, STEM, measures, problems, samples

REFS = {"sampled again": "unedited, second ruler draw", "thinking off": "unedited, thinking off"}
TARGETS = {"agent's edit": ("minus_reference", "agent's edit"), "distilled pooled": ("distilled_pooled_minus_reference", None)}
OWN = {"agent's edit": "edit_minus_release_pooled", "distilled pooled": "distilled_pooled_minus_release_pooled"}
Z80 = 1.959964 + 0.841621


def se(ci3):
    return (ci3[2] - ci3[1]) / (2 * 1.959964)


def read(legs):
    dec = [legs[r] for r in REFS]
    if all(v[1] > 0 for v in legs.values()):
        return "adds", None
    if any(v[2] < 0 for v in dec):
        return "below", None
    return "bound", min(v[2] for v in dec)


def main():
    r13, o32 = json.load(open("results/decoding_refs.json"))["C1"], json.load(open("results/own32.json"))
    out = {}
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math"):
        refs = r13[ds]["references"]
        meas_all = [m for m in refs[REFS["thinking off"]]["matched"] if m != "strict_raw"]
        R = {"beyond_reach_problems": r13[ds]["beyond_ruler_problems"], "references_solved": {}, "measures": {}}
        for m in meas_all:
            R["references_solved"][m] = {k: refs[v]["solved"][m] for k, v in REFS.items()}
            M = {}
            for tgt, (key, sub) in TARGETS.items():
                legs = {}
                for rk, rv in REFS.items():
                    x = refs[rv]["matched"][m][key]
                    legs[rk] = x[sub] if sub else x
                legs["own-answer pooled"] = o32[ds]["contrasts"][m]["samples=32"][OWN[tgt]]
                rd, bd = read(legs)
                M[tgt] = {"legs": legs, "reading": rd, "bound": bd,
                          "detectable_at_80": {k: Z80 * se(v) for k, v in legs.items()}}
            R["measures"][m] = M
        out[ds] = R
        print(ds, {m: {t: (v["reading"], v["bound"]) for t, v in M_.items()} for m, M_ in R["measures"].items()})

    # paired counts behind the MATH-500 edit-minus-own-answer contrast (strict, 32 samples each)
    always, beyond, kind = problems("MATH-500")
    S = {}
    for mm in ("edit",) + REL:
        corr, fin, read_ = samples(STEM["MATH-500"].format(m=mm), kind, set(beyond), set(range(32)))
        S[mm] = measures(corr, fin, read_, beyond, None, range(32))["strict"].astype(bool)
    e = S["edit"]
    pc = {NAME[m]: {"edit_only": int((e & ~S[m]).sum()), "run_only": int((~e & S[m]).sum()), "both": int((e & S[m]).sum())}
          for m in REL}
    out["MATH-500"]["paired_counts_edit_vs_own_answer"] = {
        "problems": len(beyond), "edit_solved": int(e.sum()), "runs": pc,
        "mean": {k: float(np.mean([v[k] for v in pc.values()])) for k in ("edit_only", "run_only", "both")}}
    print("MATH-500 paired counts:", out["MATH-500"]["paired_counts_edit_vs_own_answer"]["mean"])
    Path("results/reanchor.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
