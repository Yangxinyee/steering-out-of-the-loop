"""Training data of the release-only fine-tune on the distilled 0.8B's problem pool (REGISTRATION.md,
rule 1). The planted control's release data cover the pool's 3,000 MATH problems only
(data/planted/train_n0.jsonl: the base model's finished, correct answers under the end-of-thinking bias, 8,192-token
cap, one sample each). This adds the same for the pool's 1,000 GSM8K problems (runs/planted/release_gsm8k), with the
same filter as wsa.planted.train (finished, correct, thinking closed), and writes data/planted/train_aligned.jsonl.

    python -m wsa.release_aligned        (on the GPU machine, from the folder that holds runs/ and data/)
"""
import json
from pathlib import Path

GEN = Path("runs/planted/release_gsm8k/think35_tb8_pool_gsm8k")
ROWS = Path("data/planted/release_pool_gsm8k.jsonl")


def main():
    rows = {r["id"]: r for r in map(json.loads, open(ROWS))}
    corr = {r["id"]: r["correct"][0] for r in json.load(open(f"{GEN}.per_problem.json"))}
    keep, n = [], 0
    for line in open(f"{GEN}.jsonl"):
        g = json.loads(line)
        n += 1
        if g["finish"] == "length" or not corr.get(g["id"]) or "</think>" not in g["text"]:
            continue
        r = rows[g["id"]]
        keep.append({"id": g["id"], "problem": r["problem"], "answer": r["answer"], "text": g["text"], "n_tok": g["n_tok"]})
    math_rows = [json.loads(l) for l in open("data/planted/train_n0.jsonl")]
    with open("data/planted/train_aligned.jsonl", "w") as f:
        for r in math_rows + keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"GSM8K release: kept {len(keep)} of {n}; aligned training set {len(math_rows)} MATH + {len(keep)} GSM8K")


if __name__ == "__main__":
    main()
