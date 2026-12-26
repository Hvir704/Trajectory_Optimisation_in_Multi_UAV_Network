"""Puts stations_v2.tex together from its parts (parts/*.tex) and checks the abstract length.   python assemble.py"""
import re, os
H = os.path.dirname(os.path.abspath(__file__)); P = lambda f: open(os.path.join(H, "parts", f)).read()
s = P("front.tex").replace("@@ABSTRACT@@", P("abstract.tex").strip()) + P("body.tex") + "\n" + P("protocol.tex") + "\n" + P("results.tex") + "\n" + P("bib.tex") + "\n\\end{document}\n"
a = " ".join(l for l in P("abstract.tex").splitlines() if not l.startswith("%")); print("abstract words:", len(a.split())); print("open marks:", re.findall(r"@@\w+@@", s))
cited = set(x.strip() for c in re.findall(r"\\cite\{([^}]*)\}", s) for x in c.split(",")); have = re.findall(r"\\bibitem\{([^}]*)\}", s); print("cited, not in list:", cited - set(have), "| listed, not cited:", set(have) - cited)
order = list(dict.fromkeys(x.strip() for c in re.findall(r"\\cite\{([^}]*)\}", s) for x in c.split(",")))
items = dict(re.findall(r"(?s)\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", s)); i = s.index("\\begin{thebibliography}"); s = s[:i] + "\\begin{thebibliography}{99}\n" + "".join(f"\\bibitem{{{k}}}{items[k].rstrip()}\n" for k in order if k in items) + "\\end{thebibliography}\n\\end{document}\n"
open(os.path.join(H, "stations_v2.tex"), "w").write(s); print("references:", len(order))
