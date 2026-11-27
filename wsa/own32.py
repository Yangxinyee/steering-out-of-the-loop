"""Each model's own 32 samples on the problems no ruler sample solves, on MATH-500, GSM8K and MMLU-Pro math, read by
one rule (REGISTRATION.md, rule 4).

Problems: the always-looping problems (MMLU-Pro math: never-finished questions) on which none of the ruler's 32 samples
(eight fixes, four samples each) is finished and right. Models: the agent's edit, the three distilled 0.8B runs and the
six release-only fine-tunes on bias answers, each with 32 samples under the authors' protocol (MATH-500: the runs
of wsa.pass32; GSM8K and MMLU-Pro math: runs on the beyond-ruler problems only). Per problem and model:
  strict  some finished sample is right (primary; a cut sample never counts, as for the ruler);
  loose   some sample is right under the authors' scoring, cut or not.
MMLU-Pro math is chance-corrected (primary there): solved minus g = 1 - (1 - 1/m)^f, the chance that uniform guesses
among the m options solve the question with the f samples that give an answer (strict: finished samples; loose: samples
from which the scoring reads an option); beside it, solved with at least k correct finished samples, k the smallest
with P(Binomial(32, 1/m) >= k) < 0.05. As in wsa.pass32, the per-problem quantity is zero outside the
beyond-ruler problems and the bootstrap resamples all the set's always-looping problems (10,000 replicates,
default_rng(0), the same draws for every contrast of a set). Contrasts: every distilled run minus every release-only run
(18), the pools against each other and the edit against each pool, each run and the release-only run that solves most.
Reading (REGISTRATION.md, rule 4): the controls separate under "every pair" when all 18 pair intervals lie above zero,
under "pooled" when the pooled interval does; then the edit is "none" (edit - release-only pooled ends below half the
distilled advantage and edit - distilled pooled below zero), "adds" (edit - release-only pooled above zero) or "bound".
Reference: the base model's samples 4-7 under each of the eight fixes (the reference cells), a second ruler draw.

    python -m wsa.own32        (writes results/own32.json)
"""
import json
from math import comb
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.grade import mc_extract
from wsa.headroom_reach import n_options
from wsa.mmlu_full_ruler import FIXES8
from wsa.rescue import load

RUNS = Path("results/runs")
DIST = ("dist0", "dist1", "dist2")
REL = ("rel0", "rel1", "rel2", "rel3", "al1", "al2")
MODELS = ("edit",) + DIST + REL
NAME = {"edit": "agent's edit", "dist0": "distilled s0", "dist1": "distilled s1", "dist2": "distilled s2",
        "rel0": "release s0", "rel1": "release s1", "rel2": "release s2", "rel3": "release s3",
        "al1": "aligned s1", "al2": "aligned s2"}
TAG = {"MATH-500": "math500", "GSM8K": "gsm8k", "MMLU-Pro math": "mmlupro_math"}
STEM = {"MATH-500": "pass32/{m}/think35_math500_always32", "GSM8K": "r12/own32/{m}/think35_gsm8k_beyond32",
        "MMLU-Pro math": "r12/own32/{m}/think35_mmlupro_math_beyond32"}
REF = ("card_think", "think35_bf8192", "think35_loop", "think35_tb8", "think35_rep11", "think35_pr2", "nothink35",
       "nothink35_32k")


def problems(ds):
    """the always-looping (never-finished) problems, those no ruler sample solves, and the scoring kind"""
    def right(X, p):
        return any(X[(p, k)][0] and X[(p, k)][1] for k in range(4))
    if ds == "MMLU-Pro math":
        base = load(RUNS, "headroom/base/think35_mmlupro_math", "mc")
        always = [p for p in sorted({p for p, _ in base}) if not any(base[(p, k)][1] for k in range(4))]
        D = {nm: load(RUNS, f"headroom/fix/{st}_mmlupro_math", "mc") for nm, st in FIXES8.items()}
        kind = "mc"
    else:
        kind, tag, decs, _ = SETS[ds]
        D = {k: load(RUNS, v.format(tag), kind) for k, v in decs.items()}
        base = D.pop("base")
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
    return always, [p for p in always if not any(right(X, p) for X in D.values())], kind


def samples(stem, kind, keep, ks):
    """per (problem, k) in keep x ks: right under the authors' scoring, finished, an answer read"""
    corr = {}
    for r in json.load(open(RUNS / f"{stem}.per_problem.json")):
        if r["id"] in keep:
            for k, c in enumerate(r["correct"]):
                if k in ks:
                    corr[(r["id"], k)] = bool(c)
    fin, read = {}, {}
    for line in open(RUNS / f"{stem}.jsonl"):
        r = json.loads(line)
        key = (r["id"], r["k"])
        if key in corr:
            fin[key] = r["finish"] != "length"
            read[key] = corr[key] or (kind == "mc" and mc_extract(r["text"]) is not None)
    missing = [key for key in corr if key not in fin]
    assert not missing and len(corr) == len(keep) * len(ks), (stem, len(corr), len(missing))
    return corr, fin, read


def kmin(n, m):
    """the smallest k with P(Binomial(n, 1/m) >= k) < 0.05"""
    q = 1 / m
    tail = lambda k: sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k, n + 1))  # noqa: E731
    return next(k for k in range(n + 1) if tail(k) < 0.05)


def ktest(f, m):
    """(k, P(Binomial(f, 1/m) >= k)) for the smallest k with that tail below 0.05; (None, 0) when f is too small"""
    q = 1 / m
    tail = lambda k: sum(comb(f, j) * q ** j * (1 - q) ** (f - j) for j in range(k, f + 1))  # noqa: E731
    for k in range(1, f + 1):
        if tail(k) < 0.05:
            return k, tail(k)
    return None, 0.0


def measures(corr, fin, read, beyond, opts, ks):
    """per beyond problem: strict, loose and (multiple choice) the chance-corrected and k-correct counts"""
    s = np.array([any(corr[(p, k)] and fin[(p, k)] for k in ks) for p in beyond], float)
    lo = np.array([any(corr[(p, k)] for k in ks) for p in beyond], float)
    if opts is None:
        return {"strict": s, "loose": lo}
    m = np.array([opts[p] for p in beyond], float)
    fs = np.array([sum(fin[(p, k)] for k in ks) for p in beyond], float)
    fl = np.array([sum(read[(p, k)] for k in ks) for p in beyond], float)
    nk = np.array([sum(corr[(p, k)] and fin[(p, k)] for k in ks) for p in beyond], float)
    kq = np.array([kmin(len(ks), int(x)) for x in m], float)
    # a per-question binomial test on the model's own finished samples (REGISTRATION.md, rule 5),
    # 1[correct finished >= k_q] - P(Binomial(f_q, 1/m_q) >= k_q), k_q the smallest k with that tail < 0.05; zero
    # where f_q is too small to reach 5%
    bt = []
    for x, f, c in zip(m, fs, nk):
        k_, t_ = ktest(int(f), int(x))
        bt.append(0.0 if k_ is None else float(c >= k_) - t_)
    return {"strict": s - (1 - (1 - 1 / m) ** fs), "loose": lo - (1 - (1 - 1 / m) ** fl), "k_correct": (nk >= kq).astype(float),
            "binomial_own": np.array(bt), "strict_raw": s}


def reading(sep, D, E, X):
    if not sep:
        return "does not decide"
    if E[1] > 0:
        return "adds"
    return "none" if (E[2] < D[0] / 2 and X[2] < 0) else "bound"


def main():
    out = {}
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math"):
        always, beyond, kind = problems(ds)
        pos = {p: i for i, p in enumerate(always)}
        bi = np.array([pos[p] for p in beyond])
        opts = ({x["id"]: n_options(x["prompt"]) for x in map(json.loads, open("results/data/mmlupro_math.jsonl"))}
                if kind == "mc" else None)
        ix = np.random.default_rng(0).integers(0, len(always), (10000, len(always)))
        R = {"problems": len(always), "beyond_ruler_problems": len(beyond), "models": {}, "contrasts": {}, "reading": {}}
        Q = {}                                            # (model, n, measure) -> per always-looping problem
        for m in MODELS:
            st = STEM[ds].format(m=m)
            if not (RUNS / f"{st}.per_problem.json").exists():
                continue
            corr, fin, read = samples(st, kind, set(beyond), set(range(32)))
            R["models"][NAME[m]] = {}
            for n in (4, 32):
                for meas, v in measures(corr, fin, read, beyond, opts, range(n)).items():
                    a = np.zeros(len(always)); a[bi] = v
                    Q[(m, n, meas)] = a
                    R["models"][NAME[m]].setdefault(f"samples={n}", {})[meas] = float(v.sum())
        have = all((m, 32, "strict") in Q for m in MODELS)

        def ci(d):
            b = d[ix].sum(1)
            return [float(d.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        if have:
            for meas in sorted({k[2] for k in Q}):
                for n in (4, 32):
                    g = lambda m: Q[(m, n, meas)]                                          # noqa: E731
                    pairs = {f"{NAME[a]} - {NAME[b]}": ci(g(a) - g(b)) for a in DIST for b in REL}
                    dp, rp = np.mean([g(m) for m in DIST], 0), np.mean([g(m) for m in REL], 0)
                    top = max(REL, key=lambda m: (g(m).sum(), -REL.index(m)))
                    c = {"pairs": pairs, "pairs_above_zero": int(sum(v[1] > 0 for v in pairs.values())), "pairs_n": len(pairs),
                         "distilled_pooled_minus_release_pooled": ci(dp - rp), "edit_minus_release_pooled": ci(g("edit") - rp),
                         "edit_minus_distilled_pooled": ci(g("edit") - dp), "release_top": NAME[top],
                         "edit_minus_release_top": ci(g("edit") - g(top)),
                         "edit_minus_each": {NAME[m]: ci(g("edit") - g(m)) for m in DIST + REL}}
                    R["contrasts"].setdefault(meas, {})[f"samples={n}"] = c
                    if n == 32:
                        D_, E_, X_ = (c["distilled_pooled_minus_release_pooled"], c["edit_minus_release_pooled"],
                                      c["edit_minus_distilled_pooled"])
                        R["reading"][meas] = {"every_pair": reading(c["pairs_above_zero"] == c["pairs_n"], D_, E_, X_),
                                              "pooled": reading(D_[1] > 0, D_, E_, X_),
                                              "edit_minus_release_upper_share_of_distilled": E_[2] / D_[0] if D_[0] > 0 else None}
        ref = {f: f"r12/ref/{f}_{TAG[ds]}_beyond8" for f in REF}                   # the base model's second ruler draw
        if all((RUNS / f"{s}.per_problem.json").exists() for s in ref.values()):
            ks = set(range(4, 8))
            S = {f: samples(s, kind, set(beyond), set(range(8))) for f, s in ref.items()}
            sv = np.array([any(S[f][0][(p, k)] and S[f][1][(p, k)] for f in REF for k in ks) for p in beyond], float)
            R["reference"] = {"solved_strict": float(sv.sum())}
            if kind == "mc":
                fs = np.array([sum(S[f][1][(p, k)] for f in REF for k in ks) for p in beyond], float)
                mm = np.array([opts[p] for p in beyond], float)
                R["reference"]["solved_chance_corrected"] = float((sv - (1 - (1 - 1 / mm) ** fs)).sum())
            pr = samples(f"r12/ref/think35_{TAG[ds]}_beyond8", kind, set(beyond), set(range(8)))
            R["reference"]["protocol_samples_4_7_solved"] = float(sum(any(pr[0][(p, k)] and pr[1][(p, k)] for k in ks) for p in beyond))
        out[ds] = R
        print(ds, len(always), "always,", len(beyond), "beyond the ruler;", {k: v.get("samples=32", {}).get("strict") for k, v in R["models"].items()})
        for meas, rd in R["reading"].items():
            c = R["contrasts"][meas]["samples=32"]
            print(f"  {meas}: pairs {c['pairs_above_zero']}/{c['pairs_n']}, dist-rel {[round(x, 1) for x in c['distilled_pooled_minus_release_pooled']]}, "
                  f"edit-rel {[round(x, 1) for x in c['edit_minus_release_pooled']]}, edit-dist {[round(x, 1) for x in c['edit_minus_distilled_pooled']]} -> {rd}")
    Path("results/own32.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
