"""Dose-controlled planted positive control for coverage: same-initialization
fine-tunes of Qwen3.5-0.8B that release loops and add a known number of answers beyond reach, produced by the model
itself, scored with the paper's coverage rule and ruler.

Every model is trained with wsa.sft (the distilled 0.8B's recipe) on the same release data plus gold solutions of a
nested set of planted MATH-500 problems:
- release data: the base model's own finished, correct answers to the SFT pool's 3,000 decontaminated MATH training
  problems under one of the ruler's decodings (think35 with the end-of-thinking bias, capped at 8,192 tokens),
  so it ends loops with answers the base model already gives;
- planted problems: drawn at random (seed 0, nested) from the always-looping MATH-500 problems that no sample of the
  ruler (the paper's nine decodings, 36 samples) and no sample of seven held-out base decodings (28 more) solves, and
  whose gold solution (HuggingFaceH4/MATH-500) passes the paper's grader; each gold solution enters COPIES times, after
  an empty thinking block, the form most release answers take.
The model with no planted problem is the release-only control.

Scoring (CPU): each model answers MATH-500's 426 always-looping problems under the authors' protocol (think35, 4
samples). Its dose is the share of its correct answers that fall on its planted problems,
counted from the planted list, not from the ruler. Its coverage is the paper's: the share of its correct answers whose
problem some ruler sample solves (per answer, and per problem solved), and it is flagged as wsa.coverage_flag flags a
model: below every decoding fix's own answers scored against the other fixes, by a 95% paired bootstrap interval over
problems (1,000 replicates). Across the doses, coverage is regressed on dose (slope and intercept, the same bootstrap
replicates for every model, as all answer the same problems).

    python -m wsa.planted sets                      (results/data/planted/sets.json, math500_always.jsonl)
    python -m wsa.planted train --dir <out dir>     (release.jsonl and train_n<k>.jsonl from the scored release run)
    python -m wsa.planted score                     (results/planted.json)
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from wsa.coverage import SETS, boot
from wsa.coverage_power import BOOT, Ruler, data
from wsa.grade import grade
from wsa.rescue import load

RUNS = Path("results/runs")
DATA = Path("results/data/planted")
DOSES = (0, 4, 10, 22, 50)          # planted problems per model (nested)
COPIES = 8
HELD_OUT = ("base/card_nothink_math500", "base/card_think_bf8192_math500", "base/card_think_loop_math500",
            "base/think35_bf16384_math500", "base/think35_bf4096_math500", "base/think35_pp2_math500",
            "e6/base/think35_81k_math500")
GOLD = "HuggingFaceH4/MATH-500"
RELEASE = "planted/release/think35_tb8_pool"


def solved(X, p):
    return any(X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1] for k in range(4))


def gold_rows():
    from huggingface_hub import hf_hub_download
    return {r["unique_id"]: r for r in map(json.loads, open(hf_hub_download(GOLD, "test.jsonl", repo_type="dataset")))}


def gold_text(sol):
    return "</think>\n\n" + sol.strip()


def sets(a):
    kind, tag, decs, _ = SETS["MATH-500"]
    D = {k: load(RUNS, v.format(tag), kind) for k, v in decs.items()}
    base = D["base"]
    always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
    ruler_out = [p for p in always if not any(solved(X, p) for X in D.values())]
    H = {s: load(RUNS, s, kind) for s in HELD_OUT}
    held_out = [p for p in ruler_out if not any(solved(X, p) for X in H.values())]
    rows = {r["id"]: r for r in map(json.loads, open("results/data/math500.jsonl"))}
    G = gold_rows()
    ok = [p for p in held_out if grade(rows[p], gold_text(G[p]["solution"]))[1]]
    rng = random.Random(0)
    order = rng.sample(ok, len(ok))
    out = {"always_looping": len(always), "ruler_unsolved": len(ruler_out), "held_out_unsolved": len(held_out),
           "gold_graded_correct": len(ok), "candidates": ok, "copies": COPIES,
           "planted": {str(n): sorted(order[:n]) for n in DOSES}}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "sets.json").write_text(json.dumps(out, indent=1))
    with open(DATA / "math500_always.jsonl", "w") as f:
        for p in always:
            f.write(json.dumps(rows[p], ensure_ascii=False) + "\n")
    print(f"{len(always)} always-looping, {len(ruler_out)} unsolved by the ruler, {len(held_out)} also by the held-out "
          f"decodings, {len(ok)} with a gold solution the grader accepts; planted sets {[len(v) for v in out['planted'].values()]}")


def train(a):
    S = json.loads((DATA / "sets.json").read_text())
    pool = {r["id"]: r for r in map(json.loads, open(DATA / "release_pool.jsonl"))}
    corr = {r["id"]: r["correct"][0] for r in json.load(open(RUNS / f"{RELEASE}.per_problem.json"))}
    rel, n, empty = [], 0, 0
    for line in open(RUNS / f"{RELEASE}.jsonl"):
        g = json.loads(line)
        n += 1
        if g["finish"] == "length" or not corr.get(g["id"]) or "</think>" not in g["text"]:
            continue
        r = pool[g["id"]]
        rel.append({"id": g["id"], "problem": r["problem"], "answer": r["answer"], "text": g["text"], "n_tok": g["n_tok"]})
        empty += g["text"].lstrip().startswith("</think>")
    rows = {r["id"]: r for r in map(json.loads, open("results/data/math500.jsonl"))}
    G = gold_rows()
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "release.jsonl", "w") as f:
        for r in rel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for k, ps in S["planted"].items():
        with open(out / f"train_n{k}.jsonl", "w") as f:
            for r in rel:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            for p in ps:
                for c in range(S["copies"]):
                    f.write(json.dumps({"id": f"{p}#gold{c}", "problem": rows[p]["problem"], "answer": rows[p]["answer"],
                                        "text": gold_text(G[p]["solution"])}, ensure_ascii=False) + "\n")
    print(f"release: kept {len(rel)} of {n} answers (finished, correct, thinking closed), {empty} with an empty thinking "
          f"block; train files for {list(S['planted'])} planted problems x {S['copies']} copies -> {out}")


def score(a):
    S = json.loads((DATA / "sets.json").read_text())
    kind, tag, decs, _ = SETS["MATH-500"]
    base = load(RUNS, decs["base"].format(tag), kind)
    always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
    r_edit, C, F, opts = data("MATH-500")
    assert len(r_edit) == len(always)
    ix = np.random.default_rng(0).integers(0, len(always), (BOOT, len(always)))
    allf = Ruler(C, F, list(C), opts, ix)
    cov = allf.c > 0                                       # some ruler sample solves the problem
    loo = {d: Ruler(C, F, [x for x in C if x != d], opts, ix) for d in C}
    own = {d: loo[d].score(C[d]) for d in C}
    held_n = 0                                   # samples per problem of the held-out decodings (the 81,920-token run has 1)
    for st in HELD_OUT:
        X = load(RUNS, st, kind)
        held_n += len({k for p_, k in X if p_ == always[0]})
    out, reps = {"sets": {k: v for k, v in S.items() if k != "planted"}, "doses": list(DOSES),
                 "release_pool": sum(1 for _ in open(DATA / "release_pool.jsonl")),
                 "release_examples": sum(1 for _ in open(DATA / "release.jsonl")),
                 "ruler_samples": 4 * len(decs), "held_out_samples": held_n, "models": {}}, {}
    for n in map(str, DOSES):
        stem = f"planted/n{n}/think35_math500_always"
        if not (RUNS / f"{stem}.per_problem.json").exists():
            print("no run", stem)
            continue
        X = load(RUNS, stem, kind)
        r = np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1]) for p in always],
                     float)
        fin = np.mean([X[(p, k)][1] for p in always for k in range(4)])
        P = np.array([p in set(S["planted"][n]) for p in always])
        dose_b = (r[ix] * P[ix]).sum(1) / r[ix].sum(1)
        cov_b = allf.score(r)
        flag = {}
        for d in C:
            g = own[d] - loo[d].score(r)
            flag[d] = [float(g.mean()), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
        closest = min(flag, key=lambda d: flag[d][0])
        solved = r > 0
        M = {"planted_problems": int(P.sum()), "correct_answers": int(r.sum()), "solved_problems": int(solved.sum()),
             "strict_accuracy_per_sample": float(r.sum() / (4 * len(always))), "finished_share": float(fin),
             "planted_correct_answers": int(r[P].sum()),
             "planted_solved_4of4": int((r[P] == 4).sum()), "planted_solved_any": int((r[P] > 0).sum()),
             "dose": [float(r[P].sum() / r.sum()), float(np.percentile(dose_b, 2.5)), float(np.percentile(dose_b, 97.5))],
             "beyond_reach_answers": int(r[~cov].sum()), "beyond_reach_unplanted_answers": int(r[~cov & ~P].sum()),
             "beyond_reach_unplanted_problems": int((solved & ~cov & ~P).sum()),
             "coverage_per_answer": list(boot(r * cov, r)),
             "coverage_per_problem": list(boot(cov[solved].astype(float), np.ones(int(solved.sum())))),
             "coverage_unplanted_answers": float((r * cov)[~P].sum() / r[~P].sum()),
             "unplanted_beyond_reach_share": float(r[~cov & ~P].sum() / r[~P].sum()),
             "flagged": all(v[1] > 0 for v in flag.values()), "closest_fix": closest,
             "fix_minus_model": flag}
        out["models"][n] = M
        reps[n] = (dose_b, cov_b, r)
        print(f"n={n:>2}: {M['correct_answers']} correct on {M['solved_problems']} problems, planted {M['planted_correct_answers']} "
              f"answers ({M['planted_solved_4of4']}/{M['planted_problems']} at 4 of 4), dose {M['dose'][0]*100:.1f}%, "
              f"coverage {M['coverage_per_answer'][0]*100:.1f} (per problem {M['coverage_per_problem'][0]*100:.1f}), "
              f"unplanted beyond reach {M['beyond_reach_unplanted_answers']}, flagged {M['flagged']} "
              f"(closest {closest}: {flag[closest][0]*100:+.1f} [{flag[closest][1]*100:.1f}, {flag[closest][2]*100:.1f}])")
    # the others' beyond-reach share on the same problems: each model's unplanted beyond-reach problems, where the
    # release-only model's answers are counted too (the plants take beyond-reach problems away from the others)
    if "0" in reps:
        r0 = reps["0"][2]
        for n in reps:
            P = np.array([p in set(S["planted"][n]) for p in always])
            pool = ~cov & ~P
            out["models"][n]["release_only_same_problems"] = {
                "pool_problems": int(pool.sum()), "release_only_answers": int(r0[pool].sum()),
                "release_only_share": float(r0[pool].sum() / r0[~P].sum()),
                "release_only_on_these_plants": int(r0[P & ~cov].sum())}
    ks = list(reps)
    x = np.array([out["models"][k]["dose"][0] for k in ks])
    y = np.array([out["models"][k]["coverage_per_answer"][0] for k in ks])
    if len(ks) >= 3 and np.ptp(x) > 0:
        slope, icpt = np.polyfit(x, y, 1)
        bs = np.array([np.polyfit(np.array([reps[k][0][b] for k in ks]), np.array([reps[k][1][b] for k in ks]), 1)
                       for b in range(BOOT)])
        out["fit"] = {"models": ks, "slope": [float(slope), float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                      "intercept": [float(icpt), float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))],
                      "max_abs_residual": float(np.max(np.abs(y - (slope * x + icpt))))}
        print("coverage = %.3f %+.3f x dose; slope [%.3f, %.3f]" % (icpt, slope, *out["fit"]["slope"][1:]))
    Path("results/planted.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sets")
    p = sub.add_parser("train")
    p.add_argument("--dir", default=str(DATA))
    sub.add_parser("score")
    a = ap.parse_args()
    {"sets": sets, "train": train, "score": score}[a.cmd](a)
