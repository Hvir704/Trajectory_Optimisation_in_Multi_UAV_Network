"""Check round TWC: symbolic / numerical checks of derivative identities in draft 27 (task 1).
  python twc/checks_twc/ck_maths.py > twc/checks_twc/ck_maths.txt"""
import sympy as sp, numpy as np
from scipy.optimize import minimize_scalar
x, g, u, a, c, K, S, U, Pf, H0, W, Lam, gam, b, n, Wt, p, h0, f0 = sp.symbols('x g u a c K S U P_f H_0 W Lambda gamma b n W_t p h0 f0', positive=True)
out = []
# Prop 5: C(x) = x log2(1+g/x), C''
C = x * sp.log(1 + g / x) / sp.log(2)
out.append(("Prop5 C''", sp.simplify(sp.diff(C, x, 2) + g**2 / (x * (x + g)**2 * sp.log(2)))))
# Prop 12: phi(u) = u ln(1 + a/p), p = u + c, q = p + a; phi'' = (q-p)[u(p+q) - 2pq]/(p^2 q^2)
P = u + c; Q = P + a; phi = u * sp.log(1 + a / P)
out.append(("Prop12 phi''", sp.simplify(sp.diff(phi, u, 2) - (Q - P) * (u * (P + Q) - 2 * P * Q) / (P**2 * Q**2))))
# Prop 4(3): cross derivative of R = W/2 T_s (1 - W_b/Lam log2(1 + K gamma g_b / W_b)), T_s = U/(P_f K + H0)
gb, Wb = sp.symbols('g_b W_b', positive=True)
R = W / 2 * U / (Pf * K + H0) * (1 - Wb / Lam * sp.log(1 + K * gam * gb / Wb) / sp.log(2))
Sx = gam * gb / Wb
claim = W * gam * U / (2 * Lam * sp.log(2)) * (Pf * K**2 * Sx - H0) / ((Pf * K + H0)**2 * (1 + K * Sx)**2)
out.append(("Prop4(3) d2R/dK dg_b", sp.simplify(sp.diff(R, K, gb) - claim)))
# Prop 6: dc/dW_b = psi(x)/n, psi' = x/((1+x)^2 ln 2)
cc = Wb / n * sp.log(1 + n * gam * gb / Wb) / sp.log(2); xx = n * gam * gb / Wb
psi = lambda t: sp.log(1 + t) / sp.log(2) - t / ((1 + t) * sp.log(2))
out.append(("Prop6 dc/dWb", sp.simplify(sp.diff(cc, Wb) - psi(xx) / n)))
out.append(("Prop6 psi'", sp.simplify(sp.diff(psi(x), x) - x / ((1 + x)**2 * sp.log(2)))))
# Prop 8: eps = d ln C1/d beta
beta, ga = sp.symbols('beta g_a', positive=True)
C1 = beta * Wt * sp.log(1 + ga / (beta * Wt)) / sp.log(2); xb = ga / (beta * Wt)
out.append(("Prop8 eps", sp.simplify(sp.diff(sp.log(C1), beta) - (1 - xb / ((1 + xb) * sp.log(1 + xb))) / beta)))
# Prop 9(2): q = (c^2/b)|d/dc (b/c + a b/(2c(c-a)))| = 1 + rho(2-rho)/(2(1-rho)^2)
cv = sp.symbols('c', positive=True)
D = b / cv + a * b / (2 * cv * (cv - a)); q = sp.simplify(-cv**2 / b * sp.diff(D, cv)); rho = a / cv
out.append(("Prop9(2) q", sp.simplify(q - (1 + rho * (2 - rho) / (2 * (1 - rho)**2)))))
# Prop 4(4): d/dK [T_s ln(1+KS)] <= 0  <=>  (1+x)ln(1+x)/x >= 1 + H0/(P_f K)
Ts = U / (Pf * K + H0); expr = sp.diff(Ts * sp.log(1 + K * S), K)
num = sp.simplify(expr * (Pf * K + H0)**2 * (1 + K * S) / U)
X = K * S
target = sp.expand(X * (Pf * K + H0) - Pf * K * (1 + X) * sp.log(1 + X))   # <= 0 is the condition
out.append(("Prop4(4) sign form", sp.simplify(num - (S * (Pf * K + H0) - Pf * (1 + K * S) * sp.log(1 + K * S)))))
for name, v in out: out_s = f"{name}: residual {v}"; print(out_s)

# Prop 14 / Cor 4: implicit derivative and second-order loss, numerically against brute force
rng = np.random.default_rng(1); worst = 0; worst4 = []
for _ in range(200):
    p_ = rng.uniform(0.05, 1); Lam_, U_, Pf_, Ph_, tc_ = 1.0, 1.0, rng.uniform(0.01, 0.05), 0, rng.uniform(0.5, 2)
    A_ = rng.uniform(0.2, 2.0); B_ = rng.uniform(0.0, 0.3); kap = 1.0
    def f_(K, uu): return 1 - A_ * uu / K - B_ * K - 0.1 * uu        # h = A u / K, a = B K, b'h = 0.1 u
    def Jc(lnK, uu): K_ = np.exp(lnK); return kap * K_**(-p_) / f_(K_, uu)
    from scipy.optimize import brentq
    def foc(L, uu):
        K_ = np.exp(L); h_ = A_ * uu / K_; a_ = B_ * K_; return -p_ - (h_ - a_) / f_(K_, uu)
    def Kc(uu):
        Ls = np.linspace(-3, 5, 4001); v = [foc(L, uu) if f_(np.exp(L), uu) > 0 else np.nan for L in Ls]
        for i in range(len(Ls) - 1):
            if np.isfinite(v[i]) and np.isfinite(v[i+1]) and v[i] < 0 <= v[i+1]: return brentq(foc, Ls[i], Ls[i+1], args=(uu,), xtol=1e-14)
        return -99.0
    u0 = 1.0; L0 = Kc(u0)
    if L0 < -2.9 or L0 > 4.9: continue
    if f_(np.exp(L0), u0 * np.exp(0.02)) <= 0.05: continue
    K0 = np.exp(L0); h = A_ * u0 / K0; f = f_(K0, u0); bh = 0.1 * u0
    if f <= 0.05: continue
    e = (h * (1 - p_) - p_ * bh) / (2 * h + p_ * (1 + p_) * f)
    d = 1e-4; e_num = (Kc(u0 * np.exp(d)) - Kc(u0 * np.exp(-d))) / (2 * d)
    worst = max(worst, abs(e_num - e) / max(abs(e), 1e-3))
    D_ = 0.02; u1 = u0 * np.exp(D_); L1 = Kc(u1)
    loss = np.log(Jc(L0, u1)) - np.log(Jc(L1, u1)); pred = D_**2 * (h * (1 - p_) - p_ * bh)**2 / (2 * f * (2 * h + p_ * (1 + p_) * f))
    if pred > 1e-9 and np.isfinite(loss) and L1 > -98: worst4.append(loss / pred)
print(f"Prop14 elasticity: max relative error vs numerical implicit derivative {worst:.2e} (random models)")
print(f"Cor4 at D = 0.02: exact/predicted loss median {np.median(worst4):.3f}, range {min(worst4):.3f}-{max(worst4):.3f}")

# Prop 15: block identity and the R_F, R_S formulas against brute-force quadratic minimisation
ok = 0; dev = []; iff = []
for _ in range(2000):
    M = rng.normal(size=(2, 2)); H = M @ M.T + 0.1 * np.eye(2); gv = rng.normal(size=2); Dd = 1.0
    dx = -Dd * np.linalg.solve(H, gv)        # optimum shift
    R1 = 0.5 * dx @ H @ dx
    # fleet fixed at nominal (L error = -dx_L), beta free
    eL = -dx[1]; bopt = -H[0, 1] * eL / H[0, 0]; RF = 0.5 * np.array([bopt, eL]) @ H @ np.array([bopt, eL])
    eb = -dx[0]; Lopt = -H[0, 1] * eb / H[1, 1]; RS = 0.5 * np.array([eb, Lopt]) @ H @ np.array([eb, Lopt])
    Sch = H[1, 1] - H[0, 1]**2 / H[0, 0]
    RFf = 0.5 * (gv[1] - H[0, 1] * gv[0] / H[0, 0])**2 / Sch
    dev.append(max(abs(RF - RFf), abs((R1 - RF) - 0.5 * gv[0]**2 / H[0, 0]), abs(R1 - 0.5 * gv @ np.linalg.solve(H, gv))))
    iff.append((abs(H[0, 1]) > 0.1, abs(RF + RS - R1) < 1e-9 * R1))
print(f"Prop15: max |formula - brute force| over 2000 random positive-definite H: {max(dev):.1e}")
# counterexample to 'iff': H_bL != 0 but R_F + R_S = R1 (choose g with g_b H_LL = H_bL g_L ... solve numerically)
H = np.array([[2.0, 0.5], [0.5, 1.0]])
def gap(t):
    gv = np.array([np.cos(t), np.sin(t)]); dx = -np.linalg.solve(H, gv); R1 = 0.5 * dx @ H @ dx
    eL = -dx[1]; bo = -H[0, 1] * eL / H[0, 0]; RF = 0.5 * np.array([bo, eL]) @ H @ np.array([bo, eL])
    eb = -dx[0]; Lo = -H[0, 1] * eb / H[1, 1]; RS = 0.5 * np.array([eb, Lo]) @ H @ np.array([eb, Lo])
    return RF + RS - R1
ts = np.linspace(0, np.pi, 100001); gs = np.array([gap(t) for t in ts]); i = np.where(np.diff(np.sign(gs)))[0]
print(f"Prop15 'iff' (brief): with H_bL = 0.5 != 0, R_F + R_S - R1 changes sign at g direction(s) t = {ts[i][:3]} -> "
      f"R_F + R_S = R1 holds there although H_bL != 0, so the converse of the stated 'if' is false (the paper states only 'if')")

# Prop 13: the factor four needs equal curvature
for m, L in ((1, 1), (1, 4), (1, 9)):
    print(f"Prop13: r_u = m b^2/2, r_v = L (b - 1)^2/2 with m={m}, L={L}: nominal(u) worst / minimax worst = "
          f"{(L/2)/(m*L/(2*(np.sqrt(m)+np.sqrt(L))**2)):.2f}  ((1 + sqrt(L/m))^2 = {(1+np.sqrt(L/m))**2:.2f})")
