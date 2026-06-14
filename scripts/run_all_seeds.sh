#!/usr/bin/env bash
# Reproduce every experiment in the paper end to end.
#
# Embeddings and Tsetlin Machine training use torch (GPU if available), so the
# sweep runs from the environment that has sentence-transformers and torch
# (PYEMBED). The post-sweep analysis (baselines, receipts, editable policy,
# aggregation, figures, paper) needs only numpy, scikit-learn, matplotlib, and
# python-sat, and runs from PY.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYEMBED="${PYEMBED:-$HOME/myenv/bin/python}"   # torch + sentence-transformers (GPU)
PY="${PY:-/opt/conda/bin/python}"              # numpy, sklearn, matplotlib, python-sat
export PYTHONPATH="$ROOT/src"

echo "== 1. download data =="
$PY scripts/download_data.py

echo "== 2. precompute embeddings (sbert + lexical, both datasets) =="
for d in clinc150 banking77; do
  $PYEMBED scripts/precompute_embeddings.py --dataset "$d" --featurizer sbert
  $PY      scripts/precompute_embeddings.py --dataset "$d" --featurizer lexical
done

echo "== 3. train sweep (5 seeds x 2 datasets, sbert + lexical), GPU =="
$PYEMBED scripts/run_sweep.py --concurrency 1

echo "== 4. negative-sampling ablation (GPU) =="
$PYEMBED scripts/ablation_neg_sampling.py

echo "== 5. baselines, receipts, editable, aggregate, figures, paper =="
bash scripts/finalize.sh

echo "== done. tables in results/tables, figures in paper/figures, paper at paper/report.pdf =="
