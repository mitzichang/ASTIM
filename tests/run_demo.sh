#!/bin/bash
# CPU-only smoke test: synthetic tracks with identity swaps and fragments -> ASTIM.
set -e
cd "$(dirname "$0")/.."
D=${1:-/tmp/astim_demo}
python tests/make_synthetic.py $D
python -W ignore -m astim.run --tracks $D/tracks --dets $D/dets --feats $D/feats --out $D/astim --adapted-dir $D/adapted
