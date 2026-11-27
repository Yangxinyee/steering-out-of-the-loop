#!/bin/bash
# Every table, number and figure of the paper from the released results (CPU, a few minutes), then the comparison with
# the released copies (scripts/check_outputs.py). Run from anywhere; PYTHON runs the analyses, PYTHON_FIGURES the figure
# script and the figure comparison (requirements.txt and requirements-figures.txt; one environment can hold both).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
PYF=${PYTHON_FIGURES:-$PY}
if [ ! -d .expected ]; then                  # the released figures, kept once for the page comparison
    mkdir .expected
    cp paper/figures/*.pdf .expected/
fi
$PY -m wsa.paper_numbers                     # paper/numbers.tex and 29 tables
$PY -m wsa.paper_tables                      # paper/tables/coverage.tex, riskcov.tex
$PY -m wsa.covref_tables                     # paper/tables/covref.tex, majk.tex
$PYF paper/figures/make_figures.py           # paper/figures/*.pdf
$PYF scripts/check_outputs.py --figures-from .expected
