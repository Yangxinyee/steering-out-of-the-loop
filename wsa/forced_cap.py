"""Forced answers and their cap (CPU, existing outputs).

Budget forcing and loop stop close the base model's thinking (at 8,192 tokens, or where the loop detector fires) and let
the model write the answer within wsa.force.ANSWER_TOKENS more tokens; an answer that reaches that cap is cut. Is the
cap binding? For each forced arm: how many answers are forced, how many forced answers finish and how many reach the
cap, how many of those still repeat at the cap (the paper's loop detector on the last characters), and how long the
forced answers that finish are.

    python -m wsa.forced_cap        (writes results/forced_cap.json)
"""
import json
from pathlib import Path

import numpy as np

from wsa.force import ANSWER_TOKENS, load
from wsa.grade import TAIL_CHARS, looping

RUNS = Path("results/runs")
ARMS = {("MATH-500", "budget forcing"): "base/think35_bf8192_math500", ("MATH-500", "loop stop"): "base/think35_loop_math500",
        ("GSM8K", "budget forcing"): "base/think35_bf8192_gsm8k", ("GSM8K", "loop stop"): "base/think35_loop_gsm8k",
        ("MMLU-Pro math", "budget forcing"): "headroom/fix/think35_bf8192_mmlupro_math",
        ("MMLU-Pro math", "loop stop"): "headroom/fix/think35_loop_mmlupro_math"}


def main():
    out = {"answer_tokens": ANSWER_TOKENS, "arms": {}}
    for (ds, arm), stem in ARMS.items():
        rows = list(load(RUNS / f"{stem}.jsonl").values())
        cont = load(RUNS / f"{stem}.cont.jsonl")
        forced = [r for r in rows if r.get("forced")]
        fin = [r for r in forced if r["finish"] != "length"]
        cut = [r for r in forced if r["finish"] == "length"]
        n_ans = np.array([cont[(r["id"], r["k"])]["n_tok"] for r in fin])
        v = {"answers": len(rows), "forced": len(forced), "forced_finished": len(fin), "forced_cut": len(cut),
             "forced_cut_repeating": int(sum(looping(r["text"][-TAIL_CHARS:]) for r in cut)),
             "finished_answer_tokens_median": float(np.median(n_ans)), "finished_answer_tokens_p90": float(np.percentile(n_ans, 90)),
             "finished_over_half_cap": int((n_ans > ANSWER_TOKENS / 2).sum())}
        out["arms"][f"{ds}, {arm}"] = v
        print(f"{ds}, {arm}: {v['forced']} of {v['answers']} forced; {v['forced_cut']} reach the {ANSWER_TOKENS}-token cap "
              f"({v['forced_cut_repeating']} still repeating); finished forced answers: median {v['finished_answer_tokens_median']:.0f} "
              f"tokens, 90th pct {v['finished_answer_tokens_p90']:.0f}, {v['finished_over_half_cap']} of {len(fin)} over half the cap")
    Path("results/forced_cap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
