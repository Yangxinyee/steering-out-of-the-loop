"""Compare the regenerated tables, numbers and figures with the released copies.

    python scripts/check_outputs.py [--figures-from .expected]

Tables (paper/tables/*.tex) and paper/numbers.tex must equal the released files byte for byte (SHA-256 in
MANIFEST.tsv). Figures: each page of each regenerated PDF in paper/figures/ is rendered at 150 dpi and compared pixel by
pixel with the released PDF, whose copy scripts/reproduce_cpu.sh keeps in .expected/ (PDF files themselves carry
creation dates, so they are not compared as bytes). Exit status 1 on any difference.
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    out = {}
    for line in (ROOT / "MANIFEST.tsv").read_text().splitlines():
        if line.startswith("#") or line.startswith("path\t"):
            continue
        p, n, h = line.split("\t")
        out[p] = h
    return out


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pages(pdf, dpi=150):
    import fitz  # PyMuPDF
    out = []
    with fitz.open(pdf) as d:
        for pg in d:
            pm = pg.get_pixmap(dpi=dpi)
            out.append((pm.width, pm.height, pm.samples))
    return out


def main(a):
    M, bad = manifest(), 0
    texts = sorted((ROOT / "paper/tables").glob("*.tex")) + [ROOT / "paper/numbers.tex"]
    for p in texts:
        rel = p.relative_to(ROOT).as_posix()
        if rel not in M:
            print(f"NEW   {rel} (not among the released files)")
            bad += 1
        elif sha(p) != M[rel]:
            print(f"DIFF  {rel}")
            bad += 1
    released = [r for r in M if r.startswith("paper/tables/") or r == "paper/numbers.tex"]
    missing = [r for r in released if not (ROOT / r).exists()]
    for r in missing:
        print(f"GONE  {r}")
    bad += len(missing)
    print(f"tables and numbers: {len(texts) - bad} of {len(released)} equal to the released files byte for byte")
    if a.figures_from:
        exp = ROOT / a.figures_from
        figs = sorted(r for r in M if r.startswith("paper/figures/") and r.endswith(".pdf"))
        same = 0
        for r in figs:
            e = exp / Path(r).name
            if sha(e) != M[r]:
                print(f"BAD   {e} is not the released {r}")
                bad += 1
                continue
            if pages(ROOT / r) == pages(e):
                same += 1
            else:
                print(f"DIFF  {r} (pixels at 150 dpi)")
                bad += 1
        print(f"figures: {same} of {len(figs)} identical to the released ones at 150 dpi")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-from", help="folder holding the released figure PDFs (kept by reproduce_cpu.sh)")
    main(ap.parse_args())
