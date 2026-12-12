# Page cut menu (13 Dec 2026; draft 8 + wording fix = 14.99 pages; TWC limit 13 incl. references)
Measured by paper/cut_trial.py: each cut applied to a scratch copy, compiled twice, pages = full pages + lines on the
last page / 75. Float cuts reflow, so savings do not add; packages are measured as a whole.

Single cuts (pages saved):
- 0.93  Sec. "weak-backhaul limit and development of the rule" (tests 8-13 rule history) -> 3 sentences, no tab:weak
- 0.89  Fig. F3 regret CDF of the split rules (figure*, full width)
- 0.89  proofs of Props 4, 6, 8, 9, 10, 11 -> one-line sketches   (NOT recommended: TWC reviewers check proofs)
- 0.57  Prop. 3 (separability) with its proof and Fig. F5
- 0.44  Fig. F5 (separability)          0.44  Fig. F4 (model vs simulation; NOT recommended, it validates the model)
- 0.31  Fig. F1 (age surface)           0.31  Fig. F2 (mean optimal split)
- 0.27  Table tab:breakdown (tests 7-8 by planner and band)
- 0.21  Appendix "Computing the Delay"
- 0.08  Prop. 7 proof -> sketch

Packages (pages):
- A  rule history + F3 + breakdown table                         13.91
- B  rule history + F5 + F1 + breakdown table + delay appendix    13.77
- C  A + F5 + F1 + delay appendix                                 13.04  (+ a few sentences of tightening -> 13)
- D  C + Prop. 3                                                  13.04  (no extra gain after reflow)
Every package keeps all propositions, proofs, registered verdicts and the totals; the removed numbers stay in the
committed score files and protocols.
