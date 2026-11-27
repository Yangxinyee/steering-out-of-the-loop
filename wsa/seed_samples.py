"""Start a larger-sample run from an existing one: copy the samples 0-3 of the problems in a rows file from a
finished run into a new output, so wsa.gen, which never asks again for a sample already in the file, generates only the
new samples (the same seeding rule, so samples 0-3 are the ones it would draw). Never overwrites an existing output.

    python -m wsa.seed_samples --src runs/edit_authors/think35_math500.jsonl --rows data/planted/math500_always.jsonl \
        --out runs/pass32/edit/think35_math500_always32.jsonl
"""
import argparse
import json
from pathlib import Path


def main(a):
    out = Path(a.out)
    if out.exists():
        print(f"{out} exists, left as it is")
        return
    keep = {json.loads(x)["id"] for x in open(a.rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for line in open(a.src):
            r = json.loads(line)
            if r["id"] in keep and r["k"] < a.first:
                f.write(line if line.endswith("\n") else line + "\n")
                n += 1
    print(f"{out}: {n} samples copied from {a.src} ({len(keep)} problems)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first", type=int, default=4, help="copy samples 0 .. first-1")
    main(ap.parse_args())
