#!/bin/sh
# Build the Overleaf zip from the committed sources (run from twc/paper). Output: ../../twc_paper_overleaf.zip
set -e
rm -rf /tmp/ovl && mkdir -p /tmp/ovl/figs
cp main.tex tab_*.tex IEEEtran.cls NOTES_FOR_AUTHORS.md /tmp/ovl/
cp ../figs/F*.pdf /tmp/ovl/figs/
cd /tmp/ovl && pdflatex -interaction=nonstopmode main.tex > build1.log && pdflatex -interaction=nonstopmode main.tex > build.log
grep -E "^!|undefined" build.log && exit 1 || true
grep "Output written" build.log
rm -f build1.log main.aux main.log main.out
cd /tmp && rm -f twc_paper_overleaf.zip && cd ovl && zip -qr ../twc_paper_overleaf.zip main.tex tab_*.tex IEEEtran.cls NOTES_FOR_AUTHORS.md figs
echo "zip: /tmp/twc_paper_overleaf.zip"
