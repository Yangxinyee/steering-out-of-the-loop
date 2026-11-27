"""Training data of the second release-only recipe: the base
model's own thinking-off answers (nothink35, 8,192-token cap, one sample) to the pool's 3,000 MATH problems, finished
and correct, written as an empty thinking block and the answer (the form of the planted gold solutions).

    python -m wsa.release_nothink        (writes results/data/planted/train_nothink.jsonl)
"""
import json
from pathlib import Path

GEN = Path("results/runs/planted/release_nothink/nothink35_pool")
ROWS = Path("results/data/planted/release_pool.jsonl")


def main():
    rows = {r["id"]: r for r in map(json.loads, open(ROWS))}
    corr = {r["id"]: r["correct"][0] for r in json.load(open(f"{GEN}.per_problem.json"))}
    keep, n = [], 0
    for line in open(f"{GEN}.jsonl"):
        g = json.loads(line)
        n += 1
        if g["finish"] == "length" or not corr.get(g["id"]):
            continue
        r = rows[g["id"]]
        keep.append({"id": g["id"], "problem": r["problem"], "answer": r["answer"],
                     "text": "</think>\n\n" + g["text"].strip(), "n_tok": g["n_tok"]})
    with open("results/data/planted/train_nothink.jsonl", "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"thinking-off release answers: kept {len(keep)} of {n}")


if __name__ == "__main__":
    main()
