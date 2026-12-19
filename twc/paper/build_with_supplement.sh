#!/bin/sh
# Build a draft and the supplement together, with cross-references (xr) both ways.
#   sh twc/paper/build_with_supplement.sh drafts/main_t22_draft21.tex OUTDIR
set -e
SRC=$1; OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; cp "$HERE/$SRC" "$OUT/main.tex"; cp "$HERE/${SUPP:-supplement.tex}" "$OUT/supplement.tex"; cp "$HERE"/tab_*.tex "$HERE/IEEEtran.cls" "$OUT/"
[ -e "$OUT/figs" ] || ln -s "$HERE/figs" "$OUT/figs"
cd "$OUT"
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
grep '^\\bibcite' main.aux > supp_bibcites.tex || true
pdflatex -interaction=nonstopmode supplement.tex >/dev/null || true
pdflatex -interaction=nonstopmode supplement.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode supplement.tex >/dev/null || true
for f in main supplement; do
  echo "$f: errors $(grep -c '^!' $f.log) undefined $(grep -ci 'undefined' $f.log) overfull $(grep -c Overfull $f.log) $(pdfinfo $f.pdf | grep Pages)"
done
