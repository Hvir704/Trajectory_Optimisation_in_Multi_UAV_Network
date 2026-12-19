"""Numerical check of Corollary 4 (DELIVERY_THEORY 10ab, 19 Dec 2026): with J_c = K^(-p)/f, f = 1 - Lam u/K - c K - g Lam u,
the excess of ln J_c at the old optimal fleet after u -> u e^D is D^2 [h(1-p) - p b'h]^2 / (2 f (2h + p(1+p) f)) + O(D^3),
all terms at the old optimum (b'h = g Lam u). Random parameters; exact optimum by root-finding.
  python twc/check_blind_fleet.py > twc/check_blind_fleet.txt"""
import numpy as np
from scipy.optimize import brentq


def main():
    rng = np.random.default_rng(3); print(__doc__.split("\n")[0])
    for Dmax in (0.35, 0.1, 0.02):
        rel = []
        for t in range(2500):
            p = rng.uniform(0.2, 1.0); Lam = rng.uniform(1, 10); c = rng.uniform(0.005, 0.04); g = c * rng.uniform(0.1, 0.6)
            u = rng.uniform(0.005, 0.05)
            fval = lambda L, u: 1 - Lam * u / np.exp(L) - c * np.exp(L) - g * Lam * u
            lnJ = lambda L, u: -p * L - np.log(fval(L, u))
            foc = lambda L, u: -p - (Lam * u / np.exp(L) - c * np.exp(L)) / fval(L, u)

            def Lstar(u):
                Ls = np.linspace(np.log(1e-3), np.log(1e3), 4000); ok = fval(Ls, u) > 1e-4
                if ok.sum() < 3: return None
                a, b = Ls[ok][0], Ls[ok][-1]
                if foc(a, u) * foc(b, u) > 0: return None
                return brentq(foc, a, b, args=(u,), xtol=1e-15)
            LN = Lstar(u)
            if LN is None: continue
            h = Lam * u / np.exp(LN); bh = g * Lam * u; f = fval(LN, u)
            if f < 0.05: continue
            D = Dmax * rng.choice([-1, 1]); Lw = Lstar(u * np.exp(D))
            if Lw is None: continue
            exact = lnJ(LN, u * np.exp(D)) - lnJ(Lw, u * np.exp(D))
            pred = D ** 2 * (h * (1 - p) - p * bh) ** 2 / (2 * f * (2 * h + p * (1 + p) * f))
            if pred > 1e-12: rel.append(exact / pred)
        rel = np.array(rel)
        print(f"|D| = {Dmax}: {len(rel)} cases, exact / second-order formula median {np.median(rel):.3f}, "
              f"5-95% {np.percentile(rel, 5):.3f}-{np.percentile(rel, 95):.3f}")
    h, f, p, D = 0.080, 0.544, 0.5, 0.33
    print(f"at the test-19 medians (h {h}, f {f}, p {p}, b'h = 0) and D = {D}: {D**2*(h*(1-p))**2/(2*f*(2*h+p*(1+p)*f))*100:.3f}%")

if __name__ == "__main__":
    main()
