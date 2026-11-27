"""Thinking-off fine-tunes (REGISTRATION.md, rule 2): do the fine-tunes on the base model's own correct thinking-off
answers answer better than the base model does with thinking off? Both run with thinking off at the full budget
(nothink35_32k, 4 samples, the same seeds); accuracy is finished and right; the difference is paired by problem on the
problems the test uses (MATH-500's 426 and GSM8K's 934 always-looping problems, MMLU-Pro math's 842 never-finished
questions), for each run and the two averaged, with 95% bootstrap intervals over problems (10,000 replicates).
Descriptive beside it: the same fine-tunes with thinking on (the authors' protocol) against the base model with thinking
off.

    python -m wsa.b2_thinking_off        (writes results/b2_thinking_off.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.rescue import load

RUNS = Path("results/runs")
BASE_OFF = {"MATH-500": "e3/test/nothink35_32k_math500", "GSM8K": "e3/test/nothink35_32k_gsm8k",
            "MMLU-Pro math": "headroom/fix/nothink35_32k_mmlupro_math"}
OFF = {"MATH-500": "nothink35_32k_math500_always", "GSM8K": "nothink35_32k_gsm8k_always",
       "MMLU-Pro math": "nothink35_32k_mmlupro_math"}
ON = {"MATH-500": "think35_math500_always", "GSM8K": "think35_gsm8k_always", "MMLU-Pro math": "think35_mmlupro_math"}


def problems(ds):
    if ds == "MMLU-Pro math":
        base = load(RUNS, "headroom/base/think35_mmlupro_math", "mc")
        return [p for p in sorted({p for p, _ in base}) if not any(base[(p, k)][1] for k in range(4))], "mc"
    kind, tag, decs, _ = SETS[ds]
    base = load(RUNS, decs["base"].format(tag), kind)
    return [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))], kind


def acc(X, probs):
    return np.array([np.mean([bool(X[(p, k)][0] and X[(p, k)][1]) for k in range(4)]) for p in probs])


def ci(d, ix):
    b = d[ix].mean(1)
    return [float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    out = {}
    for ds in ("MATH-500", "GSM8K", "MMLU-Pro math"):
        probs, kind = problems(ds)
        ix = np.random.default_rng(0).integers(0, len(probs), (10000, len(probs)))
        b = acc(load(RUNS, BASE_OFF[ds], kind), probs)
        R = {"problems": len(probs), "base_thinking_off": float(b.mean()), "off": {}, "on": {}}
        for mode, stems in (("off", OFF), ("on", ON)):
            runs = {}
            for k in (1, 2):
                st = f"planted/nothink_s{k}/{stems[ds]}"
                if (RUNS / f"{st}.per_problem.json").exists():
                    runs[f"s{k}"] = acc(load(RUNS, st, kind), probs)
            for nm, a in runs.items():
                R[mode][nm] = {"accuracy": float(a.mean()), "minus_base_off": ci(a - b, ix)}
            if len(runs) == 2:
                av = (runs["s1"] + runs["s2"]) / 2
                R[mode]["averaged"] = {"accuracy": float(av.mean()), "minus_base_off": ci(av - b, ix)}
        out[ds] = R
        print(ds, len(probs), "base off", round(b.mean() * 100, 1),
              {m: {k: [round(x * 100, 1) for x in v["minus_base_off"]] for k, v in R[m].items()} for m in ("off", "on")})
    Path("results/b2_thinking_off.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
