"""Mixture control: when does coverage flag real added ability? (CPU, existing outputs.)

The planted fine-tunes and the spike-in place answers on problems no ruler sample solves, so coverage falls with them
by construction. Here the added answers are a different model's actual correct answers, drawn at random from all its
correct answers on the always-looping problems (not preselected as uncovered): Qwen3.5-2B under the protocol, or the
distilled 0.8B. Each decoding fix d in turn is the release the mixture is built on: its own correct answers plus m
answers of the donor, so that a share s = m / (A_d + m) of the mixture's correct answers comes from the donor. The ruler
is the other seven fixes (as wsa.coverage_power's leave-one-fix-out); the mixture is flagged when fix d's own coverage
exceeds the mixture's with a 95% paired bootstrap interval over problems above zero (1,000 replicates). 40 random draws
per share; the detection limit is the smallest share flagged in at least 80% of draws. Sets: the always-looping problems
of MATH-500 and GSM8K. For comparison with the spike-in, the same donors are also mixed into the agent's edit's answers
and scored by the paper's flag rule (below every fix's own answers, each against the other seven).

    python -m wsa.coverage_mix        (writes results/coverage_mix.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_flag import STEMS as DISTILLED
from wsa.coverage_power import BOOT, PLACEMENTS, Ruler, data
from wsa.coverage_ref import TWO_B
from wsa.rescue import load

RUNS = Path("results/runs")
SHARES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8)
DONORS = {"Qwen3.5-2B": TWO_B, "distilled 0.8B": DISTILLED}


def counts(ds, stem):
    kind, tag, decs, _ = SETS[ds]
    base = load(RUNS, decs["base"].format(tag), kind)
    always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
    X = load(RUNS, stem, kind)
    return np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1]) for p in always],
                    float)


def draws(base_w, donor, s, rng):
    """PLACEMENTS mixtures: base answers plus m donor answers drawn without replacement (None if the donor is too small)"""
    m = int(round(s / (1 - s) * base_w.sum()))
    units = np.repeat(np.arange(len(donor)), donor.astype(int))
    if m > len(units):
        return None
    return [base_w + np.bincount(rng.choice(units, m, replace=False), minlength=len(donor)) for _ in range(PLACEMENTS)]


def main():
    out = {}
    for ds in ("MATH-500", "GSM8K"):
        r, C, F, opts = data(ds)
        ix = np.random.default_rng(0).integers(0, len(r), (BOOT, len(r)))
        loo = {d: Ruler(C, F, [x for x in C if x != d], opts, ix) for d in C}
        own = {d: loo[d].score(C[d]) for d in C}
        R = {"problems": len(r), "fix_own": {d: float(own[d].mean()) for d in C}, "donors": {}}
        for nm, stems in DONORS.items():
            dn = counts(ds, stems[ds])
            rng = np.random.default_rng(0)
            D = {"correct_answers": int(dn.sum()), "donor_coverage_against_other_fixes": {}, "into_fix": {}, "into_edit": {}}
            for d in C:
                D["donor_coverage_against_other_fixes"][d] = float(loo[d].score(dn).mean())
                rows = []
                for s in SHARES:
                    W = draws(C[d], dn, s, rng)
                    if W is None:
                        rows.append({"share": s, "feasible": False})
                        continue
                    det = [np.percentile(own[d] - loo[d].score(w), 2.5) > 0 for w in W]
                    rows.append({"share": s, "feasible": True, "flagged": float(np.mean(det)),
                                 "mean_gap": float(np.mean([(own[d] - loo[d].score(w)).mean() for w in W]))})
                lim = next((x["share"] for x in rows if x.get("feasible") and x["flagged"] >= 0.8), None)
                D["into_fix"][d] = {"limit": lim, "rows": rows}
            rows = []
            for s in SHARES:                  # into the edit's answers, the paper's flag rule (below every fix)
                W = draws(r, dn, s, rng)
                if W is None:
                    rows.append({"share": s, "feasible": False})
                    continue
                det = [all(np.percentile(own[d] - loo[d].score(w), 2.5) > 0 for d in C) for w in W]
                rows.append({"share": s, "feasible": True, "flagged": float(np.mean(det))})
            D["into_edit"] = {"limit": next((x["share"] for x in rows if x.get("feasible") and x["flagged"] >= 0.8), None),
                              "rows": rows}
            lims = {d: v["limit"] for d, v in D["into_fix"].items()}
            known = [v for v in lims.values() if v is not None]
            D["into_fix_smallest"] = min(known) if known else None
            D["into_fix_flagged_on_every_fix"] = None if None in lims.values() else max(lims.values())
            D["into_fix_flagged_on"] = sum(v is not None for v in lims.values())
            R["donors"][nm] = D
            print(f"{ds} {nm} ({int(dn.sum())} correct answers): limit by base fix {lims}; into the edit {D['into_edit']['limit']}")
            for d in C:
                print(f"    {d:12s} own {own[d].mean()*100:5.1f}  donor vs other fixes {D['donor_coverage_against_other_fixes'][d]*100:5.1f}")
        out[ds] = R
    Path("results/coverage_mix.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
