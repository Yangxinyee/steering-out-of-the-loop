"""Power analysis: how many new MATH test problems the equal-sampling test needs, by
spike-in placements as wsa.coverage_power, from the MATH-500 own-32 outputs (CPU; no new samples).

A synthetic set of N new problems is drawn with replacement from MATH-500's always-looping problems (scaled by their
share of all problems, 426 of 500), keeping each problem's per-model solved indicators at 32 samples (strict, as
wsa.own32; zero outside the problems no ruler sample solves). Two questions, 40 sets per N, 1,000 bootstrap replicates
over problems each (95% percentile intervals, as wsa.own32):
  power   a target that only releases, one release-only run drawn at random, gets an addition of half the distilled
          advantage planted (that share of the set's beyond-ruler problems, at random among those it misses); detected
          when target - the other five release-only runs pooled lies above zero;
  as is   the edit as observed (+6 of 101 on MATH-500): the share of sets reading "adds" (lower end above zero) and
          "none" (upper end below half the distilled advantage, edit - distilled below zero).

    python -m wsa.heldout_power        (writes results/heldout_power.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.own32 import DIST, REL, STEM, problems, samples

SIZES = (500, 750, 1000, 1500, 2000, 3000, 4500)
SETS_PER_N, BOOT = 40, 1000


def main():
    always, beyond, kind = problems("MATH-500")
    bset = set(beyond)
    solved = {}
    for m in ("edit",) + DIST + REL:
        corr, fin, _ = samples(STEM["MATH-500"].format(m=m), kind, set(beyond), set(range(32)))
        solved[m] = np.array([float(p in bset and any(corr[(p, k)] and fin[(p, k)] for k in range(32))) for p in always])
    is_b = np.array([p in bset for p in always])
    e, r, d = solved["edit"], np.mean([solved[m] for m in REL], 0), np.mean([solved[m] for m in DIST], 0)
    half = (d - r).sum() / is_b.sum() / 2                          # half the distilled advantage, per beyond-ruler problem
    rng = np.random.default_rng(0)
    out = {"always_share": len(always) / 500, "beyond_share_of_always": float(is_b.mean()),
           "half_distilled_per_beyond_problem": float(half), "sizes": {}}
    for N in SIZES:
        n_al = int(round(N * len(always) / 500))
        det, adds, none = 0, 0, 0
        for _ in range(SETS_PER_N):
            ix = rng.integers(0, len(always), n_al)
            E, Rr, Dd, B = e[ix].copy(), r[ix], d[ix], is_b[ix]
            bix = rng.integers(0, n_al, (BOOT, n_al))
            ci = lambda x: np.percentile(x[bix].sum(1), [2.5, 97.5])          # noqa: E731
            # as is
            lo, hi = ci(E - Rr)
            _, hx = ci(E - Dd)
            adds += lo > 0
            none += (hi < half * B.sum()) and (hx < 0)
            # power: a release-only run as the target, half the distilled advantage planted where it misses
            j = REL[rng.integers(len(REL))]
            T = solved[j][ix].copy()
            P_ = np.mean([solved[m][ix] for m in REL if m != j], 0)
            cand = np.flatnonzero(B & (T == 0))
            k = min(len(cand), int(round(half * B.sum())))
            T[rng.choice(cand, k, replace=False)] = 1.0
            det += ci(T - P_)[0] > 0
        out["sizes"][N] = {"always_looping": n_al, "beyond_ruler_expected": float(n_al * is_b.mean()),
                           "power_half_distilled": det / SETS_PER_N, "as_is_adds": adds / SETS_PER_N,
                           "as_is_none": none / SETS_PER_N}
        print(N, out["sizes"][N])
    Path("results/heldout_power.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
