#!/usr/bin/env bash
# Usage: bash run.sh               -> full pipeline (training + prediction, ~7 h on one L4 GPU)
#        bash run.sh --inference   -> prediction only with our trained models (~1 h)
set -e
cd "$(dirname "$0")"
pip install -q -r requirements.txt
python main.py "$@"
