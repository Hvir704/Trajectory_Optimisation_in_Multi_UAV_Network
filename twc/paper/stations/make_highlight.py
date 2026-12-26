"""Sections III to V, version 1 (approved basis) against version 2, red = removed, blue = new. Builds /tmp/bhl/stations_v2_highlighted.pdf.   python make_highlight.py"""
import os, re, shutil, subprocess as sp
H = os.path.dirname(os.path.abspath(__file__)); B = "/tmp/bhl"; os.makedirs(B, exist_ok=True); rd = lambda f: open(os.path.join(H, f)).read()
v1, v2 = rd("stations_v1.tex"), rd("stations_v2.tex"); pre = v2[:v2.index("\\begin{document}")]; bib = v2[v2.index("\\begin{thebibliography}"):]
b1 = v1[v1.index("\\setcounter{section}{2}") + len("\\setcounter{section}{2}"):v1.index("\\begin{thebibliography}")]; b2 = rd("parts/body.tex")
strip = lambda s: "\n".join(l for l in s.splitlines() if not l.lstrip().startswith("% src"))
box = lambda s: re.sub(r"(\\(?:cite|ref|eqref)\{[^}]*\})", r"\\mbox{\1}", s)
pre += "\\makeatletter\\newlabel{sec:transfer}{{VII-C}{7}}\\makeatother\n"
head = "\\begin{document}\n\\title{Sections III to V: version 1 (25 Dec) to version 2\\\\ \\large red = removed, blue = new; the other sections are all new}\\maketitle\n\\setcounter{section}{2}\n"
for n, b in (("a", b1), ("b", b2)): open(f"{B}/{n}.tex", "w").write(pre + head + box(strip(b)) + "\n" + bib)
for f in os.listdir(os.path.join(H, "figs")): shutil.copy(os.path.join(H, "figs", f), B)
shutil.copy(os.path.join(H, "..", "IEEEtran.cls"), B)
d = sp.run(["latexdiff", "--type=UNDERLINE", "--math-markup=whole", "--graphics-markup=none", "a.tex", "b.tex"], cwd=B, capture_output=True, text=True).stdout
d = re.sub(r"\\providecommand\{\\DIFaddtex\}.*", r"\\providecommand{\\DIFaddtex}[1]{{\\protect\\color{blue}#1}}", d); open(f"{B}/stations_v2_highlighted.tex", "w").write(d)
for _ in range(3): sp.run(["pdflatex", "-interaction=nonstopmode", "stations_v2_highlighted.tex"], cwd=B, capture_output=True)
L = open(f"{B}/stations_v2_highlighted.log", errors="ignore").read(); print("errors", len(re.findall(r"(?m)^!", L)), re.findall(r"(?m)^!.*", L)[:5]); print(re.findall(r".*ndefined.*", L)[:8]); print(re.findall(r"Output written.*", L))
