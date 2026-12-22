"""Condition of the fading-direction proposition (DELIVERY_THEORY 10aq, prop:direction): delta(W) = u_w(W) - u(W), u = 1/C_1, is
nonnegative and nonincreasing in the access band W.
 1. A loss of mean gain g -> s g, 0 < s < 1 (proved): |du/dg| = ln2 / (W (W+g) ln^2(1+g/W)) is nonincreasing in W, because
    (1+x) ln^2(1+x) / x^2 decreases in x (equivalent to ln(1+x) >= 2x/(2+x)). Checked on a grid.
 2. Random channels: Rayleigh/Rician fast fading averaged in the hover, log-normal shadowing of zero-median dB with one value per hover, and both.
    Smallest mean SNR x = g/W above which the condition holds for all larger x (dimensionless: W u = q(x); delta decreasing in W).
 3. The range of x on the paper's access grids.
  python twc/check_fading_direction.py > twc/check_fading_direction.txt"""
import numpy as np, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]


def main():
    print(__doc__.split("\n")[0]); x = np.logspace(-8, 12, 400001)
    phi = np.where(x < 1e-4, 1 - x**2 / 12 * 1.0, (1 + x) * np.log1p(x)**2 / x**2); m = x >= 1e-3
    print(f"1. (1+x) ln^2(1+x)/x^2 decreasing: {bool((np.diff(phi[m]) < 0).all())}; ln(1+x) - 2x/(2+x) >= 0: {bool((np.log1p(x[m]) - 2*x[m]/(2+x[m]) > 0).all())}")
    gh, wh = np.polynomial.hermite_e.hermegauss(80); wh = wh / wh.sum(); gl, wl = np.polynomial.laguerre.laggauss(120); k = wl > 1e-30; gl, wl = gl[k], wl[k] / wl[k].sum()
    from scipy.stats import ncx2
    def rice(K):
        if K == 0: return gl, wl
        p = (np.arange(4000) + .5) / 4000; return ncx2.ppf(p, 2, 2 * K) / (2 * (1 + K)), np.full(4000, 1 / 4000)
    X = np.logspace(-3, 9, 1201)                                              # fixed g = 1: W = 1/x
    def u(xx, S, G): return 1 / ((np.log1p(xx[:, None] * S * G[0][None]) / np.log(2)) @ G[1]) * xx       # 1/(W E log2(1+x S G)), W = 1/x
    for sig in (0, 3, 6, 10):
        for name, G in (("no fast fading", (np.ones(1), np.ones(1))), ("Rayleigh", rice(0)), ("Rician 10 dB", rice(10))):
            if sig == 0 and name == "no fast fading": continue
            uw = u(X, 1.0, G) if sig == 0 else sum(w * u(X, 10**(sig * z / 10), G) for z, w in zip(gh, wh)); d = uw - u(X, 1.0, (np.ones(1), np.ones(1)))
            ok = np.r_[np.diff(d) >= -1e-12 * d[1:], True] & (d >= 0); bad = np.where(~ok)[0]; t = X[bad[-1] + 1] if len(bad) else X[0]
            print(f"2. shadowing {sig:2d} dB, {name:15s}: holds for all mean SNR >= {10*np.log10(t):6.1f} dB" + (" (whole range from -30 dB)" if not len(bad) else ""))
    import heldout19_channels as t19
    for part, P in t19.PART.items():
        v = [ga / (b * W) for W in P["WTS"] for ga in P["GAS"] for b in t19.BETAS]
        print(f"3. part {part}: x from {10*np.log10(min(v)):.1f} to {10*np.log10(max(v)):.1f} dB")

    rng = np.random.default_rng(5); bad = badc = up = 0
    for _ in range(20000):                                                    # random increasing convex J, arbitrary common penalty, ten-point grids
        W = np.arange(1, 10) / 10 * rng.choice([2e5, 1e6]); g = 10**rng.uniform(5.5, 9.5); s = 10**(-rng.uniform(0, 20) / 10)
        a, b = 1 / (W * np.log2(1 + g / W)), 1 / (W * np.log2(1 + s * g / W)); k = np.quantile(np.r_[a, b], np.sort(rng.random(4))); c = rng.exponential(1, 5)
        J = lambda y: (c[0] * y + sum(ci * np.maximum(y - q, 0) for ci, q in zip(c[1:], k))) / a.min(); P = rng.normal(0, rng.uniform(.1, 20), 9)
        i, j = (J(a) + P).argmin(), (J(b) + P).argmin(); bad += j < i; up += j > i; badc += (np.diff(b - a) > 1e-18).any()
    print(f"4. 20000 random objectives with a lower gain: split moved down {bad}, up {up}; condition violated {badc}")

if __name__ == "__main__": main()
