#!/bin/bash
# Regenerates every number, figure and the PDF of the note. Needs python3 (numpy, matplotlib), g++, pdflatex.
set -e
cd "$(dirname "$0")"
OUT=${1:-build}
python3 toy.py "$OUT"
g++ -std=c++14 -O2 -Wall test_sigma.cc -o "$OUT/test_sigma"
g++ -std=c++14 -O2 -Wall scale_check.cc -o "$OUT/scale_check"
"$OUT/scale_check"
"$OUT/test_sigma" "$OUT/test_vectors.csv" | tee "$OUT/cpp_check.txt"
python3 -c "import re,json,sys; t=open('$OUT/cpp_check.txt').read(); v=[float(x) for x in re.findall(r'(\d\.\d+e[-+]\d+)',t)]; json.dump({'max_rel_diff':max(v)},open('$OUT/cpp_check.json','w'))"
python3 make_tex.py "$OUT"
cp SigmaMKKPi.h "$OUT/"
(cd "$OUT" && for i in 1 2 3; do pdflatex -interaction=nonstopmode note.tex > latex.log; done)
echo "PDF: $OUT/note.pdf"
