import re, subprocess, sys, os
os.chdir("/tmp/cuts")
base=open("base.tex").read()
def env_span(t, label):
    i=t.index("\\label{%s}"%label)
    m=None
    for mm in re.finditer(r"\\begin\{(figure\*?|table\*?|proposition|corollary|lemma|algorithm)\}", t[:i]): m=mm
    env=m.group(1); j=t.index("\\end{%s}"%env, i)+len("\\end{%s}"%env)
    return m.start(), j
def drop_env(t,label):
    a,b=env_span(t,label); return t[:a]+t[b:]
def proof_after(t,label):
    i=t.index("\\label{%s}"%label); a=t.index("\\begin{proof}",i); b=t.index("\\end{proof}",a)+len("\\end{proof}")
    return a,b
def shorten_proof(t,label):
    a,b=proof_after(t,label); return t[:a]+"\\begin{proof}[Sketch] Standard; full proof in the supplementary material.\\end{proof}"+t[b:]
def section_body(t, title_regex, keep=""):
    m=re.search(title_regex,t); a=m.end(); n=re.search(r"\\(sub)?section\{",t[a:]); b=a+n.start()
    return t[:a]+"\n"+keep+"\n"+t[b:]
def measure(t,name):
    open("trial.tex","w").write(t)
    for _ in range(2): subprocess.run(["pdflatex","-interaction=nonstopmode","trial.tex"],capture_output=True)
    pages=int(re.search(r"Pages:\s+(\d+)",subprocess.run(["pdfinfo","trial.pdf"],capture_output=True,text=True).stdout).group(1))
    last=subprocess.run(["pdftotext","-layout","-f",str(pages),"-l",str(pages),"trial.pdf","-"],capture_output=True,text=True).stdout
    lines=len([l for l in last.splitlines() if l.strip()])
    return pages-1+lines/75.0
B=measure(base,"base")
C={}
C["fig:cdf (regret CDF figure*)"]=lambda t: drop_env(t,"fig:cdf")
C["tab:breakdown (per planner/band table)"]=lambda t: drop_env(t,"tab:breakdown")
C["fig:surface (F1)"]=lambda t: drop_env(t,"fig:surface")
C["fig:sep (F5)"]=lambda t: drop_env(t,"fig:sep")
C["fig:beta (F2)"]=lambda t: drop_env(t,"fig:beta")
C["fig:model (F4)"]=lambda t: drop_env(t,"fig:model")
C["sec:weak -> 3 sentences, no tab:weak"]=lambda t: section_body(drop_env(t,"tab:weak"),r"\\subsection\{The weak-backhaul limit[^}]*\}\\label\{sec:weak\}","Tests 8--13 developed the rule; their protocols and verdicts are in the repository. "*4)
C["proofs of Props 4,6,8,9,10,11 -> sketches"]=lambda t: [t:=shorten_proof(t,l) for l in ("prop:fleet","prop:gb","prop:below","prop:line","prop:osc","prop:screen")][-1]
C["Prop 3 (separability) + proof + F5"]=lambda t: (lambda u: u[:env_span(u,'prop:sep')[0]]+u[proof_after(u,'prop:sep')[1]:])(drop_env(t,"fig:sep"))
C["Prop 7 (unimodal) proof -> sketch"]=lambda t: shorten_proof(t,"prop:unimodal")
C["appendix 'Computing the Delay'"]=lambda t: (lambda i: t[:i]+t[t.index("\\begin{thebibliography}") if "\\begin{thebibliography}" in t[i:] else len(t):])(t.index("\\section{Computing the Delay}"))
for n,f in ([] if len(sys.argv)>1 else C.items()):
    try:
        v=measure(f(base),n); print(f"{B-v:5.2f} pages  {n}", flush=True)
    except Exception as e: print("ERR",n,e)
print(f"base {B:.2f}")

def pkgA(t): return drop_env(drop_env(C["sec:weak -> 3 sentences, no tab:weak"](t),"fig:cdf"),"tab:breakdown")
def pkgB(t):
    t=C["sec:weak -> 3 sentences, no tab:weak"](t)
    for l in ("fig:sep","fig:surface","tab:breakdown"): t=drop_env(t,l)
    return C["appendix 'Computing the Delay'"](t)
for n,f in (("A: rule history compressed + regret-CDF figure + breakdown table",pkgA),("B: rule history + F5 + F1 + breakdown table + delay appendix",pkgB)):
    v=measure(f(base),n); print(f"{n}: {v:.2f} pages", flush=True)

def pkgC(t):
    t=C["sec:weak -> 3 sentences, no tab:weak"](t)
    for l in ("fig:cdf","tab:breakdown","fig:sep","fig:surface"): t=drop_env(t,l)
    return C["appendix 'Computing the Delay'"](t)
def pkgD(t):
    t=pkgC(t); return t[:env_span(t,'prop:sep')[0]]+t[proof_after(t,'prop:sep')[1]:]
for n,f in (("C: A + F5 + F1 + delay appendix",pkgC),("D: C + Prop 3 (separability) and its proof",pkgD)):
    v=measure(f(base),n); print(f"{n}: {v:.2f} pages", flush=True)
