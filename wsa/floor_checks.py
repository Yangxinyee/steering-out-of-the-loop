"""Accuracy checks (REGISTRATION.md, rules 4 and 6): the accuracy criterion for "adds" (REGISTRATION.md, rule 2)
applied to the edit and to the release-only floor, written under keys "C2", "C2b" and "C3".

"C2": the agent's edit run with thinking off at the full budget (nothink35_32k) against the base model with
thinking off.
"C2b" (rule 6): the nine controls (three distilled runs, six release-only runs on bias answers) run the same way, read
by the rule of wsa.own32 with accuracy with thinking off as the measure (every pair primary, pooled beside; none /
adds / bound, D = distilled pooled minus release-only pooled), and each control against the base model.
"C3": each of the six release-only fine-tunes on bias answers run with the end-of-thinking bias (think35_tb8) against
the base model with the same bias, and the six averaged per problem.
All: 4 samples with the same seeds, accuracy = finished and right, paired by problem on the problems the test uses
(MATH-500's 426 and GSM8K's 934 always-looping problems, MMLU-Pro math's 842 never-finished questions), 95% bootstrap
intervals over problems (10,000 replicates, default_rng(0)). Reading of "C2" and "C3" (rule 2): an interval above zero
on at least two of the three sets.

    python -m wsa.floor_checks        (writes results/floor_checks.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.b2_thinking_off import BASE_OFF, acc, ci, problems
from wsa.own32 import DIST, NAME, REL, reading
from wsa.rescue import load


def eot_tail(stem, probs):             # of a run's cut samples, the share that end repeating the end-of-thinking token
    keep, n, d = set(probs), 0, 0
    for line in open(RUNS / f"{stem}.jsonl"):
        r = json.loads(line)
        if r["id"] in keep and r["finish"] == "length":
            n += 1
            d += r["text"][-400:].count("</think>") >= 5
    return d / n if n else 0.0


def loose(X, probs):                   # the authors' scoring, which reads an answer from a cut sample too (descriptive)
    return np.array([np.mean([bool(X[(p, k)][0]) for k in range(4)]) for p in probs])


def answer_before_repeat(stem, probs):  # of a run's cut samples, the share with a boxed answer before the repeated tokens
    keep, n, a = set(probs), 0, 0
    for line in open(RUNS / f"{stem}.jsonl"):
        r = json.loads(line)
        if r["id"] in keep and r["finish"] == "length":
            n += 1
            i = r["text"].find("</think>", 10)
            a += "\\boxed" in (r["text"][:i] if i > 0 else r["text"])
    return a / n if n else 0.0


def fin(X, probs):                     # the share of a run's samples that finish (descriptive)
    return float(np.mean([bool(X[(p, k)][1]) for p in probs for k in range(4)]))

RUNS = Path("results/runs")
SETTAG = {"MATH-500": "math500", "GSM8K": "gsm8k", "MMLU-Pro math": "mmlupro_math"}
BASE_TB8 = {"MATH-500": "e3/test/think35_tb8_math500", "GSM8K": "e3/test/think35_tb8_gsm8k",
            "MMLU-Pro math": "headroom/fix/think35_tb8_mmlupro_math"}
FLOOR = ("rel0", "rel1", "rel2", "rel3", "al1", "al2")
FLOOR_NAME = {"rel0": "release s0", "rel1": "release s1", "rel2": "release s2", "rel3": "release s3",
              "al1": "aligned s1", "al2": "aligned s2"}


def have(st):
    return (RUNS / f"{st}.per_problem.json").exists()


def main():
    out = {"C2": {}, "C2b": {}, "C3": {}}
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math"):
        probs, kind = problems(ds)
        ix = np.random.default_rng(0).integers(0, len(probs), (10000, len(probs)))
        tag = SETTAG[ds]
        st = f"r12/off/edit/nothink35_32k_{tag}"                                  # key "C2"
        if have(st):
            b = acc(load(RUNS, BASE_OFF[ds], kind), probs)
            e = acc(load(RUNS, st, kind), probs)
            out["C2"][ds] = {"problems": len(probs), "base_thinking_off": float(b.mean()), "edit_thinking_off": float(e.mean()),
                             "edit_minus_base": ci(e - b, ix)}
        offs = {m: f"r12/off/{m}/nothink35_32k_{tag}" for m in DIST + REL}         # key "C2b"
        if have(st) and all(have(s) for s in offs.values()):
            BL = load(RUNS, BASE_OFF[ds], kind)
            b = acc(BL, probs)
            e = acc(load(RUNS, st, kind), probs)
            L = {m: load(RUNS, s, kind) for m, s in offs.items()}
            A = {m: acc(L[m], probs) for m in offs}
            dp, rp = np.mean([A[m] for m in DIST], 0), np.mean([A[m] for m in REL], 0)
            pairs = {f"{NAME[d]} - {NAME[r]}": ci(A[d] - A[r], ix) for d in DIST for r in REL}
            Dc, E, X = ci(dp - rp, ix), ci(e - rp, ix), ci(e - dp, ix)
            top = max(REL, key=lambda m: A[m].mean())                     # ties: the first in REL's order
            above = sum(v[1] > 0 for v in pairs.values())
            out["C2b"][ds] = {"problems": len(probs), "base_thinking_off": float(b.mean()), "edit_thinking_off": float(e.mean()),
                              "accuracy": {NAME[m]: float(a.mean()) for m, a in A.items()},
                              "finished": {NAME[m]: fin(L[m], probs) for m in offs},
                              "base_finished": fin(BL, probs),
                              "minus_base": {NAME[m]: ci(a - b, ix) for m, a in A.items()},
                              "release_pooled_minus_base": ci(rp - b, ix), "distilled_pooled_minus_base": ci(dp - b, ix),
                              "pairs": pairs, "pairs_above_zero": int(above), "pairs_n": len(pairs),
                              "distilled_pooled_minus_release_pooled": Dc, "edit_minus_release_pooled": E,
                              "edit_minus_distilled_pooled": X, "release_top": NAME[top],
                              "edit_minus_release_top": ci(e - A[top], ix),
                              "edit_minus_each": {NAME[m]: ci(e - a, ix) for m, a in A.items()},
                              "reading": {"every_pair": reading(above == len(pairs), Dc, E, X),
                                          "pooled": reading(Dc[1] > 0, Dc, E, X)}}
        runs = {m: f"r12/tb8/{m}/think35_tb8_{tag}" for m in FLOOR}                # key "C3"
        if all(have(s) for s in runs.values()):
            B = load(RUNS, BASE_TB8[ds], kind)
            b = acc(B, probs)
            L = {m: load(RUNS, s, kind) for m, s in runs.items()}
            A = {m: acc(L[m], probs) for m in runs}
            av = np.mean(list(A.values()), 0)
            out["C3"][ds] = {"problems": len(probs), "base_bias": float(b.mean()), "base_finished": fin(B, probs),
                             "base_cut_eot_tail": eot_tail(BASE_TB8[ds], probs),
                             "loose_averaged_minus_base": ci(np.mean([loose(L[m], probs) for m in runs], 0) - loose(B, probs), ix),
                             "runs_cut_answer_before_repeat": ({FLOOR_NAME[m]: answer_before_repeat(st_, probs) for m, st_ in runs.items()}
                                                               if kind != "mc" else None),
                             "runs_cut_eot_tail": {FLOOR_NAME[m]: eot_tail(st_, probs) for m, st_ in runs.items()},
                             "runs": {FLOOR_NAME[m]: {"accuracy": float(a.mean()), "finished": fin(L[m], probs),
                                                      "minus_base": ci(a - b, ix)} for m, a in A.items()},
                             "averaged": {"accuracy": float(av.mean()), "minus_base": ci(av - b, ix)}}
    for c, key in (("C2", "edit_minus_base"), ("C3", None)):
        if len(out[c]) == 3:
            above = sum((v[key] if key else v["averaged"]["minus_base"])[1] > 0 for v in out[c].values())
            out[c + "_reading"] = {"sets_above_zero": int(above), "reading": "i" if above >= 2 else "ii"}
    Path("results/floor_checks.json").write_text(json.dumps(out, indent=1))
    for ds, v in out["C2b"].items():
        print("C2b", ds, v["pairs_above_zero"], "/", v["pairs_n"], {k: [round(x * 100, 1) for x in v[k]] for k in
              ("distilled_pooled_minus_release_pooled", "edit_minus_release_pooled", "edit_minus_distilled_pooled")}, v["reading"])
    for c in ("C2", "C3"):
        for ds, v in out[c].items():
            d = v["edit_minus_base"] if c == "C2" else v["averaged"]["minus_base"]
            print(c, ds, [round(x * 100, 1) for x in d])
        if c + "_reading" in out:
            print(c, out[c + "_reading"])


if __name__ == "__main__":
    main()
