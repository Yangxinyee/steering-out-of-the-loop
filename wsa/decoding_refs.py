"""Analysis rule (REGISTRATION.md, rule 7), offline: the zero reference (key "C1", with the thinking-off reference when
its samples exist) and finishing with thinking off (key "C2").

Zero reference ("C1"). The unedited model's second ruler draw (four new samples, k = 4-7, under each of the eight
fixes; 32 samples per problem) only releases by construction. On the problems no ruler sample solves, each model's
own 32 samples (wsa.own32) are compared with it, paired by problem, with own-32's per-problem quantities (zero outside
the beyond-ruler problems), measures and bootstrap draws (10,000 replicates over the set's always-looping problems,
default_rng(0)):
  unmatched  each model's 32 samples against the reference's 32;
  matched    per problem, a model keeps its samples in index order up to and including its F-th finished one, F the
             number of the reference's 32 samples that finish there (all 32 when it finishes fewer; none when F = 0);
             the reference keeps all of its samples.
Reading (GSM8K, strict counting; MMLU-Pro math: beyond chance): (i) the edit is not above the reference, the lower end
of edit - reference at or below zero, unmatched and matched; (ii) otherwise. Reported for every set and every model.
Thinking-off reference, when present (r13/b0): the unedited model with thinking off at the full budget, samples
k = 4-35 (4-7 are the reference's thinking-off samples), read the same way in place of the reference.

Finishing with thinking off ("C2"). With thinking off at the full budget (four samples, the same seeds; r12/off cells
and the self-training runs of wsa.b2_thinking_off): each run's finished share, and on the samples both arms finish
(paired by problem and sample index, as
wsa.within_reach) the edit minus the base model, minus the release-only runs pooled and minus the distilled runs
pooled, and self-training minus the base model; ratio of sums, bootstrap over problems (10,000, default_rng(0)).
Reading: on a set where the accuracy criterion puts the edit above the base model (or, on MMLU-Pro math, above the
release-only runs), the gain "keeps" if the both-finished difference lies above zero and "is finishing" otherwise.

    python -m wsa.decoding_refs        (writes results/decoding_refs.json)
"""
import json
from math import comb
from pathlib import Path

import numpy as np

from wsa.b2_thinking_off import BASE_OFF, OFF, problems as off_problems
from wsa.headroom_reach import n_options
from wsa.own32 import DIST, MODELS, NAME, REF, REL, STEM, TAG, ktest, problems, samples
from wsa.rescue import load

RUNS = Path("results/runs")
ZERO = "unedited, second ruler draw"
B0 = "unedited, thinking off"
B0_STEM = "r13/b0/nothink35_32k_{tag}_own32"


def zero_samples(ds, beyond, kind):
    """the reference's 32 samples per problem, re-indexed 0-31 (fix j, new sample k -> 4j + k - 4)"""
    corr, fin, read = {}, {}, {}
    for j, f in enumerate(REF):
        c, fn, rd = samples(f"r12/ref/{f}_{TAG[ds]}_beyond8", kind, set(beyond), set(range(4, 8)))
        for (p, k), v in c.items():
            key = (p, 4 * j + k - 4)
            corr[key], fin[key], read[key] = v, fn[(p, k)], rd[(p, k)]
    return corr, fin, read


def b0_samples(ds, beyond, kind):
    """the thinking-off reference's samples k = 4-35, re-indexed 0-31; None if they are missing"""
    st = B0_STEM.format(tag=TAG[ds])
    if not (RUNS / f"{st}.per_problem.json").exists():
        return None
    c, fn, rd = samples(st, kind, set(beyond), set(range(4, 36)))
    return ({(p, k - 4): v for (p, k), v in c.items()}, {(p, k - 4): v for (p, k), v in fn.items()},
            {(p, k - 4): v for (p, k), v in rd.items()})


def kmin(n, m):
    if n == 0:
        return 1
    q = 1 / m
    tail = lambda k: sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k, n + 1))  # noqa: E731
    return next((k for k in range(n + 1) if tail(k) < 0.05), n + 1)


def measures_kept(S, beyond, opts, kept):
    """own-32's measures with a per-problem list of kept sample indices"""
    corr, fin, read = S
    s = np.array([any(corr[(p, k)] and fin[(p, k)] for k in kept[p]) for p in beyond], float)
    lo = np.array([any(corr[(p, k)] for k in kept[p]) for p in beyond], float)
    if opts is None:
        return {"strict": s, "loose": lo}
    m = np.array([opts[p] for p in beyond], float)
    fs = np.array([sum(fin[(p, k)] for k in kept[p]) for p in beyond], float)
    fl = np.array([sum(read[(p, k)] for k in kept[p]) for p in beyond], float)
    nk = np.array([sum(corr[(p, k)] and fin[(p, k)] for k in kept[p]) for p in beyond], float)
    kq = np.array([kmin(len(kept[p]), int(x)) for p, x in zip(beyond, m)], float)
    bt = []
    for x, f, c in zip(m, fs, nk):
        k_, t_ = ktest(int(f), int(x))
        bt.append(0.0 if k_ is None else float(c >= k_) - t_)
    return {"strict": s - (1 - (1 - 1 / m) ** fs), "loose": lo - (1 - (1 - 1 / m) ** fl), "k_correct": (nk >= kq).astype(float),
            "binomial_own": np.array(bt), "strict_raw": s}


def matched_kept(S, beyond, F):
    """per problem, the indices up to and including the F[p]-th finished sample (all 32 if fewer finish)"""
    fin = S[1]
    kept = {}
    for p in beyond:
        ks, n = [], 0
        for k in range(32):
            if n >= F[p]:
                break
            ks.append(k)
            n += fin[(p, k)]
        kept[p] = ks
    return kept


def c1(out):
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math"):
        always, beyond, kind = problems(ds)
        pos = {p: i for i, p in enumerate(always)}
        bi = np.array([pos[p] for p in beyond])
        opts = ({x["id"]: n_options(x["prompt"]) for x in map(json.loads, open("results/data/mmlupro_math.jsonl"))}
                if kind == "mc" else None)
        ix = np.random.default_rng(0).integers(0, len(always), (10000, len(always)))
        full = {p: list(range(32)) for p in beyond}

        def spread(v):
            a = np.zeros(len(always)); a[bi] = v
            return a

        def ci(d):
            b = d[ix].sum(1)
            return [float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        refs = {ZERO: zero_samples(ds, beyond, kind)}
        b0 = b0_samples(ds, beyond, kind)
        if b0 is not None:
            refs[B0] = b0
        S = {m: samples(STEM[ds].format(m=m), kind, set(beyond), set(range(32))) for m in MODELS}
        R = {"beyond_ruler_problems": len(beyond), "references": {}}
        for rn, Z in refs.items():
            F = {p: sum(Z[1][(p, k)] for k in range(32)) for p in beyond}
            Qz = {meas: spread(v) for meas, v in measures_kept(Z, beyond, opts, full).items()}
            Rz = {"finished_per_problem_mean": float(np.mean(list(F.values()))),
                  "solved": {meas: float(v.sum()) for meas, v in Qz.items()}, "unmatched": {}, "matched": {}, "reading": {}}
            for mode in ("unmatched", "matched"):
                Q = {}
                for m in MODELS:
                    kept = full if mode == "unmatched" else matched_kept(S[m], beyond, F)
                    for meas, v in measures_kept(S[m], beyond, opts, kept).items():
                        Q[(m, meas)] = spread(v)
                for meas in Qz:
                    g = lambda m: Q[(m, meas)]                                                   # noqa: E731
                    rp, dp = np.mean([g(m) for m in REL], 0), np.mean([g(m) for m in DIST], 0)
                    Rz[mode][meas] = {"solved": {NAME[m]: float(g(m).sum()) for m in MODELS},
                                      "minus_reference": {NAME[m]: ci(g(m) - Qz[meas]) for m in MODELS},
                                      "release_pooled_minus_reference": ci(rp - Qz[meas]),
                                      "distilled_pooled_minus_reference": ci(dp - Qz[meas])}
            for meas in Qz:
                lo_u = Rz["unmatched"][meas]["minus_reference"][NAME["edit"]][1]
                lo_m = Rz["matched"][meas]["minus_reference"][NAME["edit"]][1]
                Rz["reading"][meas] = {"edit": "i" if (lo_u <= 0 and lo_m <= 0) else "ii",
                                       "release_pooled_above_reference": bool(
                                           Rz["unmatched"][meas]["release_pooled_minus_reference"][1] > 0
                                           or Rz["matched"][meas]["release_pooled_minus_reference"][1] > 0)}
            R["references"][rn] = Rz
        out.setdefault("C1", {})[ds] = R


def ratio_ci(num, den, ix):
    r = num[ix].sum(1) / den[ix].sum(1)
    return [float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def c2(out):
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math"):
        probs, kind = off_problems(ds)
        ix = np.random.default_rng(0).integers(0, len(probs), (10000, len(probs)))
        tag = TAG[ds]
        runs = {"base": BASE_OFF[ds], "edit": f"r12/off/edit/nothink35_32k_{tag}",
                **{m: f"r12/off/{m}/nothink35_32k_{tag}" for m in DIST + REL},
                "self s1": f"planted/nothink_s1/{OFF[ds]}", "self s2": f"planted/nothink_s2/{OFF[ds]}"}
        X = {a: load(RUNS, st, kind) for a, st in runs.items()}
        fin = {a: float(np.mean([bool(X[a][(p, k)][1]) for p in probs for k in range(4)])) for a in X}

        def both(a, b):
            """per problem: samples both finish, a right among them, b right among them"""
            n = np.array([sum(X[a][(p, k)][1] and X[b][(p, k)][1] for k in range(4)) for p in probs], float)
            ca = np.array([sum(X[a][(p, k)][1] and X[b][(p, k)][1] and X[a][(p, k)][0] for k in range(4)) for p in probs], float)
            cb = np.array([sum(X[a][(p, k)][1] and X[b][(p, k)][1] and X[b][(p, k)][0] for k in range(4)) for p in probs], float)
            return n, ca, cb

        R = {"problems": len(probs), "finished": {NAME.get(a, a): v for a, v in fin.items()}, "both_finished": {}}
        n, ce, cb = both("edit", "base")
        R["both_finished"]["edit - base"] = {"samples": int(n.sum()), "edit": float(ce.sum() / n.sum()),
                                             "other": float(cb.sum() / n.sum()), "diff": ratio_ci(ce - cb, n, ix)}
        for pool, ms in (("release-only pooled", REL), ("distilled pooled", DIST)):
            N, D = np.zeros(len(probs)), np.zeros(len(probs))
            for m in ms:
                n, ce, cm = both("edit", m)
                N += n; D += ce - cm
            R["both_finished"][f"edit - {pool}"] = {"samples": int(N.sum()), "diff": ratio_ci(D, N, ix)}
        N, D = np.zeros(len(probs)), np.zeros(len(probs))
        for s_ in ("self s1", "self s2"):
            n, cs, cb = both(s_, "base")
            N += n; D += cs - cb
        R["both_finished"]["self-training - base"] = {"samples": int(N.sum()), "diff": ratio_ci(D, N, ix)}
        out.setdefault("C2", {})[ds] = R
    fc = json.load(open("results/floor_checks.json"))
    rd = {}
    for ds, R in out["C2"].items():
        if fc["C2"][ds]["edit_minus_base"][1] > 0:
            rd[f"{ds}: edit - base"] = "keeps" if R["both_finished"]["edit - base"]["diff"][1] > 0 else "is finishing"
        if fc["C2b"][ds]["edit_minus_release_pooled"][1] > 0:
            rd[f"{ds}: edit - release-only pooled"] = ("keeps" if R["both_finished"]["edit - release-only pooled"]["diff"][1] > 0
                                                       else "is finishing")
    out["C2_reading"] = rd


def main():
    out = {}
    c1(out)
    c2(out)
    Path("results/decoding_refs.json").write_text(json.dumps(out, indent=1))
    for ds, R in out["C1"].items():
        for rn, Rz in R["references"].items():
            u, m_ = Rz["unmatched"]["strict"], Rz["matched"]["strict"]
            print("C1", ds, rn, "solved", round(Rz["solved"]["strict"], 1),
                  "edit-ref", [round(x, 1) for x in u["minus_reference"][NAME["edit"]]],
                  "matched", [round(x, 1) for x in m_["minus_reference"][NAME["edit"]]],
                  "rel-ref", [round(x, 1) for x in u["release_pooled_minus_reference"]], Rz["reading"]["strict"])
    for ds, R in out["C2"].items():
        print("C2", ds, {k: [round(x * 100, 1) for x in v["diff"]] for k, v in R["both_finished"].items()})
    print("C2 reading", out["C2_reading"])


if __name__ == "__main__":
    main()
