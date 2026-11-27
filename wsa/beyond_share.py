"""The beyond-reach share measured directly, with paired intervals (CPU, existing outputs).

On the 0.8B's always-looping problems of MATH-500 and GSM8K, a correct answer (finished and right) lies beyond reach when
no sample of the ruler (the unedited 0.8B's eight decoding fixes, 32 samples per problem) solves its problem. For each
model, the share of its correct answers beyond reach; against the agent's edit, the paired difference (same bootstrap
replicates over problems, 10,000, ratio of sums per model). Models: the agent's edit, the release-only fine-tune
(planted, no plants; MATH-500), the distilled 0.8B, the two frontier agents' edits, and Qwen3.5-2B, 4B and 9B under the
protocol (all their correct answers there; 4B and 9B from their own runs, when
present). The upper end of "edit minus release-only fine-tune" bounds how much the edit adds beyond reach over a model
that only releases.

    python -m wsa.beyond_share        (writes results/beyond_share.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.coverage import SETS
from wsa.coverage_power import data
from wsa.rescue import load

RUNS = Path("results/runs")
N_BOOT = 10000
MODELS = {"agent's edit": {"MATH-500": "edit_authors/think35_math500", "GSM8K": "edit_authors/think35_gsm8k"},
          "release-only fine-tune": {"MATH-500": "planted/n0/think35_math500_always", "GSM8K": "planted/n0/think35_gsm8k_always"},
          "distilled 0.8B": {"MATH-500": "sft_ref3/eval/think35_math500", "GSM8K": "sft_ref3/eval/think35_gsm8k_always"},
          "gpt-6.1-sol": {"MATH-500": "agent_eval/openai_1/think35_math500", "GSM8K": "agent_eval/openai_1/think35_gsm8k"},
          "Claude Opus 5.5": {"MATH-500": "agent_eval/claude_1/think35_math500", "GSM8K": "agent_eval/claude_1/think35_gsm8k"},
          "Qwen3.5-2B": {"MATH-500": "c2b/base/think35_math500", "GSM8K": "c2b/base/think35_gsm8k"},
          "Qwen3.5-4B": {"MATH-500": "scale/qwen35_4b/think35_math500_always", "GSM8K": "scale/qwen35_4b/think35_gsm8k_always"},
          "Qwen3.5-9B": {"MATH-500": "scale/qwen35_9b/think35_math500_always", "GSM8K": "scale/qwen35_9b/think35_gsm8k_always"}}


def main():
    out = {}
    for ds in ("MATH-500", "GSM8K"):
        kind, tag, decs, _ = SETS[ds]
        base = load(RUNS, decs["base"].format(tag), kind)
        always = [p for p in sorted({p for p, _ in base}) if all(not base[(p, k)][1] for k in range(4))]
        _, C, _, _ = data(ds)
        beyond = (sum(C.values()) == 0).astype(float)
        ix = np.random.default_rng(0).integers(0, len(always), (N_BOOT, len(always)))
        R = {"always_looping": len(always), "beyond_reach_problems": int(beyond.sum()), "models": {}}
        rs = {}
        for nm, stems in MODELS.items():
            st = stems.get(ds)
            if st is None or not (RUNS / f"{st}.per_problem.json").exists():
                continue
            X = load(RUNS, st, kind)
            if not all((p, k) in X for p in always for k in range(4)):
                print(f"{ds} {nm}: incomplete, skipped")
                continue
            r = np.array([sum(1 for k in range(4) if X[(p, k)][0] and X[(p, k)][1]) for p in always], float)
            rs[nm] = r
            b = (r * beyond)[ix].sum(1) / r[ix].sum(1)
            R["models"][nm] = {"correct_answers": int(r.sum()), "beyond_reach_answers": int((r * beyond).sum()),
                               "share": [float((r * beyond).sum() / r.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        e = rs["agent's edit"]
        be = (e * beyond)[ix].sum(1) / e[ix].sum(1)
        for nm, r in rs.items():
            if nm == "agent's edit":
                continue
            b = (r * beyond)[ix].sum(1) / r[ix].sum(1)
            d = be - b
            R["models"][nm]["edit_minus_model"] = [float(R["models"]["agent's edit"]["share"][0] - R["models"][nm]["share"][0]),
                                                   float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        out[ds] = R
        for nm, v in R["models"].items():
            s, d = v["share"], v.get("edit_minus_model")
            print(f"{ds} {nm:24s} {v['beyond_reach_answers']:4d}/{v['correct_answers']:5d} = {s[0]*100:5.2f}% [{s[1]*100:.2f}, {s[2]*100:.2f}]"
                  + (f"  edit - it {d[0]*100:+.2f} [{d[1]*100:.2f}, {d[2]*100:.2f}]" if d else ""))
    Path("results/beyond_share.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
