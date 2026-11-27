"""Is the distilled 0.8B flagged by coverage under the rule the spike-ins are scored by (wsa.coverage_power)? On the
always-looping problems of GSM8K and MATH-500, each decoding fix in turn is left out and its own correct answers are
scored against the other fixes; the distilled 0.8B (and, for reference, the agent's edit) is scored against the same
ruler. A model is flagged when every fix's own coverage exceeds its coverage with a 95% paired bootstrap interval
over problems (1,000 replicates) above zero. CPU, existing outputs.

    python -m wsa.coverage_flag        (writes results/coverage_flag.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_power import BOOT, Ruler, data
from wsa.rescue import load

RUNS = Path("results/runs")
STEMS = {"GSM8K": "sft_ref3/eval/think35_gsm8k_always", "MATH-500": "sft_ref3/eval/think35_math500"}


def main():
    out = {}
    for ds, stem in STEMS.items():
        r, C, F, opts = data(ds)
        kind, tag, decs, _ = SETS[ds]
        base = load(RUNS, decs["base"].format(tag), kind)
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        S = load(RUNS, stem, kind)
        rs = np.array([sum(1 for k in range(4) if S.get((p, k), (0, 0))[0] and S.get((p, k), (0, 0))[1]) for p in always],
                      float)
        ix = np.random.default_rng(0).integers(0, len(r), (BOOT, len(r)))
        fixes = {}
        for d in C:
            ru = Ruler(C, F, [x for x in C if x != d], opts, ix)
            own, dist, edit = ru.score(C[d]), ru.score(rs), ru.score(r)
            g = own - dist
            fixes[d] = {"fix_own": float(own.mean()), "distilled": float(dist.mean()), "edit": float(edit.mean()),
                        "fix_minus_distilled": [float(g.mean()), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]}
        closest = min(fixes, key=lambda d: fixes[d]["fix_minus_distilled"][0])
        out[ds] = {"flagged": all(v["fix_minus_distilled"][1] > 0 for v in fixes.values()), "closest_fix": closest,
                   "fixes": fixes}
        print(ds, "flagged:", out[ds]["flagged"], "closest:", closest,
              [round(x * 100, 1) for x in fixes[closest]["fix_minus_distilled"]])
    Path("results/coverage_flag.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
