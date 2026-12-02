# TWC draft: notes for the authors (2 Dec 2026)

Overleaf: upload twc_paper_overleaf.zip as a new project (New Project -> Upload Project). Compiles with pdfLaTeX;
main file main.tex; IEEEtran.cls included (the repository's copy); no .bib (references inline).

Traceability: every number is in a generated table (tab_*.tex from make_tables.py), a generated figure (figs/ from
make_figs.py), or carries a "% src:" comment naming the committed file on branch twc-explore. numbers.txt lists the
table numbers with their sources. Rebuild: python twc/make_tables.py; python twc/make_figs.py (from the repo root).

Open items before submission
1. Citation [3] (the TVT paper): final title once fixed; "submitted to IEEE TVT" until accepted. TWC asks for
   related submissions to be declared; the TVT manuscript may need to be uploaded as a supporting document.
2. Affiliations, IEEE membership grades, funding acknowledgment.
3. Bibliographic details to verify against the publishers' pages: [1] Kaul et al. INFOCOM 2012 pages; [2] Yates et
   al. JSAC 2021; [10] Al-Hourani et al. WCL 2014; [11] Harrison 1985; [12] Gudmundson 1991. [6]-[8] are cited as
   arXiv preprints; replace with the journal versions where they exist. [4], [5] are 2026 arXiv preprints.
4. Venue: TWC (wireless parameter optimised: the band split) or TCOM. Both 13 pages for new submissions; the draft is
   7 pages, so there is room for test 9 and more analysis.
5. Held-out test 9 (registered 56d0739; weak-backhaul branch of Corollary 1) is running; its result goes into
   Section VII and possibly the abstract.
6. Stated limits a reviewer may push on: full-duplex across sub-bands (no half-duplex model), communication energy not
   charged, backhaul-unaware planners, one simulator, six-point split grid, private-repository registration.
7. Test 8's V2 failure is reported in the text (Section VII-C); keep it.
