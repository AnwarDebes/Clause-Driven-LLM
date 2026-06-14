#!/usr/bin/env bash
# Post-sweep: baselines, receipts, editable policy, aggregation, figures, paper.
# Run after scripts/run_sweep.py has populated results/runs/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-/opt/conda/bin/python}"
export PYTHONPATH="$ROOT/src"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-32}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

echo "== baselines =="
$PY scripts/run_baselines.py --dataset clinc150 --featurizer sbert --seed 42
$PY scripts/run_baselines.py --dataset banking77 --featurizer sbert --seed 42

echo "== receipts =="
$PY scripts/eval_receipts.py --dataset clinc150 --featurizer sbert --seed 42 --n 200

echo "== editable policy =="
$PY scripts/eval_editable.py --dataset clinc150 --featurizer sbert --seed 42 --k 15
$PY scripts/eval_editable.py --dataset banking77 --featurizer sbert --seed 42 --k 15

echo "== aggregate + paper inputs + figures =="
$PY scripts/aggregate_results.py
$PY scripts/make_paper_inputs.py
$PY scripts/make_figures.py

echo "== compile paper =="
cd paper
pdflatex -interaction=nonstopmode report.tex >/dev/null 2>&1 || true
bibtex report >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode report.tex >/dev/null 2>&1 || true
pdflatex -interaction=nonstopmode report.tex >/dev/null 2>&1 || true
echo "done. paper at paper/report.pdf"
grep "Output written" report.log || true
