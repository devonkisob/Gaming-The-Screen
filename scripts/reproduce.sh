#!/usr/bin/env bash
# Reproduce every result and figure in results/ (about 50 minutes; models use 2 CPU cores).
# Put the two PUMF files in data/ first (see README.md: Data).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q tests
python scripts/run.py --dataset cchs           --csv data/pumf_cchs.csv    --exp e0 e0b base e1 e2 e2a e3
python scripts/run.py --dataset cis            --csv data/CIS2022_PUMF.csv --exp e0 e0b base e1 e2 e2a e3 e3b
python scripts/run.py --dataset cchs-selfrated --csv data/pumf_cchs.csv    --exp e0 base e1
