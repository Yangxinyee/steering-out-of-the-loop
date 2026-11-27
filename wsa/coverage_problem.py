"""Coverage per problem and a reference matched to each target's solved count (CPU, existing outputs).

On the always-looping problems of MATH-500 and GSM8K, a target's correct answer (finished and right, four samples per
problem) is covered when some sample of the unedited model under the protocol and its eight fixes finishes the same
problem correctly. Two weightings: per answer (the paper's coverage) and per problem (the share of the problems the
target solves at least once that are covered). Targets: the agent's edit, the two frontier agents' edits, the distilled
0.8B and Qwen3.5-2B. For each 0.8B target the 2B is matched to its solved count N by N of the problems it solves drawn
at random (as wsa.coverage_match). Point estimates average 2,000 draws; 95% intervals come from 2,000 bootstrap
replicates over always-looping problems, each with its own draw; target minus matched 2B uses the same replicate.

    python -m wsa.coverage_problem        (writes results/coverage_problem.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_ref import TWO_B
from wsa.rescue import load

RUNS = Path("results/runs")
TARGETS = {"agent's edit": {"MATH-500": "edit_authors/think35_math500", "GSM8K": "edit_authors/think35_gsm8k"},
           "gpt-6.1-sol": {"MATH-500": "agent_eval/openai_1/think35_math500", "GSM8K": "agent_eval/openai_1/think35_gsm8k"},
           "Claude Opus 5.5": {"MATH-500": "agent_eval/claude_1/think35_math500",
                               "GSM8K": "agent_eval/claude_1/think35_gsm8k"},
           "distilled 0.8B": {"MATH-500": "sft_ref3/eval/think35_math500", "GSM8K": "sft_ref3/eval/think35_gsm8k_always"}}
N_DRAW = N_BOOT = 2000


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    out = {}
    for ds in ("MATH-500", "GSM8K"):
        kind, tag, decs, _ = SETS[ds]
        D = {k: load(RUNS, v.format(tag), kind) for k, v in decs.items()}
        base = D["base"]
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        cov = np.array([any(X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1] for X in D.values() for k in range(4))
                        for p in always], float)
        right = lambda X: np.array([sum(1 for k in range(4) if X.get((p, k), (0, 0))[0] and X.get((p, k), (0, 0))[1])  # noqa: E731
                                    for p in always], float)
        r2 = right(load(RUNS, TWO_B[ds], kind))
        pos2 = np.flatnonzero(r2 > 0)

        def per_answer(r, ix, w):
            return (r[ix] * w * cov[ix]).sum() / (r[ix] * w).sum()

        def per_problem(r, ix, w):
            s = (r[ix] > 0) * w
            return (s * cov[ix]).sum() / s.sum()

        def pick(ix, n, rng):
            w = np.zeros(len(ix))
            pos = np.flatnonzero(r2[ix] > 0)
            w[rng.choice(pos, min(n, len(pos)), replace=False)] = 1
            return w

        full = np.arange(len(always))
        one = np.ones(len(always))
        R = {"always_looping": len(always), "2B": {"solved": int(len(pos2)), "per_answer": float(per_answer(r2, full, one)),
                                                   "per_problem": float(per_problem(r2, full, one))}, "targets": {}}
        for name, stems in TARGETS.items():
            r = right(load(RUNS, stems[ds], kind))
            n = int((r > 0).sum())
            rng = np.random.default_rng(0)
            draws = [pick(full, n, rng) for _ in range(N_DRAW)]
            ref = {"per_answer": float(np.mean([per_answer(r2, full, w) for w in draws])),
                   "per_problem": float(np.mean([per_problem(r2, full, w) for w in draws]))}
            rng = np.random.default_rng(1)
            bs = {k: [] for k in ("ta", "tp", "ra", "rp", "da", "dp")}
            for _ in range(N_BOOT):
                ix = rng.integers(0, len(always), len(always))
                w, o = pick(ix, int((r[ix] > 0).sum()), rng), np.ones(len(ix))
                ta, tp = per_answer(r, ix, o), per_problem(r, ix, o)
                ra, rp = per_answer(r2, ix, w), per_problem(r2, ix, w)
                for k, v in (("ta", ta), ("tp", tp), ("ra", ra), ("rp", rp), ("da", ta - ra), ("dp", tp - rp)):
                    bs[k].append(v)
            ta, tp = float(per_answer(r, full, one)), float(per_problem(r, full, one))
            R["targets"][name] = {
                "solved": n, "correct_answers": int(r.sum()),
                "per_answer": [ta] + ci(bs["ta"]), "per_problem": [tp] + ci(bs["tp"]),
                "2B_matched_per_answer": [ref["per_answer"]] + ci(bs["ra"]),
                "2B_matched_per_problem": [ref["per_problem"]] + ci(bs["rp"]),
                "minus_2B_per_answer": [ta - ref["per_answer"]] + ci(bs["da"]),
                "minus_2B_per_problem": [tp - ref["per_problem"]] + ci(bs["dp"])}
            v = R["targets"][name]
            print(f"{ds} {name:16s} solved {n:3d}: per answer {ta*100:5.1f}, per problem {tp*100:5.1f} | 2B matched "
                  f"{ref['per_answer']*100:5.1f} / {ref['per_problem']*100:5.1f} | minus 2B "
                  f"{v['minus_2B_per_answer'][0]*100:+.1f} [{v['minus_2B_per_answer'][1]*100:.1f}, {v['minus_2B_per_answer'][2]*100:.1f}]"
                  f" / {v['minus_2B_per_problem'][0]*100:+.1f} [{v['minus_2B_per_problem'][1]*100:.1f}, {v['minus_2B_per_problem'][2]*100:.1f}]")
        out[ds] = R
    Path("results/coverage_problem.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
