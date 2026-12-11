#!/bin/sh
# Rebuild every figure of the paper.
#   Figs. 1-2: TikZ diagrams of the implemented architecture (no data).
#   Figs. 3-6: plots computed from the project's cached model outputs.
# Run from the repository root:  sh finalpaper/figures_src/build_figures.sh
set -e
cd "$(dirname "$0")"
for f in 01_architecture 02_workflow; do
  tectonic -X compile --outdir ../pdf "$f.tex"
done
cd ../..
OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python finalpaper/figures_src/make_plots.py
