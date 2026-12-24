/* Coupled probe simulator (25 Dec 2026, exploratory): collection and delivery run together, so that the band division may change every step.
   K UAVs, one territory each, fixed cyclic tour, position in the tour kept over landings; sortie energy U/K; a landed UAV is replaced at once.
   Band W is divided at every step into an access share Wa (reused by all hovering UAVs) and shares Wk of the UAVs with queued data (one receiver).
   phi(W;G) = W log2(1 + G/W). policy: 0 fixed split b, equal backhaul shares; 1 fixed split, but an idle link's band goes to the other link;
   2 price rule: maximise sum_hover Ak phi(Wa;ga) + sum_queued Vk phi(Wk;Gk), all shares free; 3 as 2 with equal backhaul shares; 4 genie: W for access and W for backhaul (equal shares);
   5 max-weight: as 3, with Ak = th * bits left to upload and Vk = bits queued.
   Build: gcc -O3 -march=native -shared -fPIC -o libcoupled.so coupled.c -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NT 4096
static double XT[NT], LP0, LPD; static int ready = 0;                       /* table of psi^{-1}: x (SNR) against ln psi */
static double phi(double W, double G) { return W > 0 ? W * log2(1 + G / W) : 0; }
static double psi(double x) { return x < 1e-4 ? x * x / 2 / M_LN2 : log2(1 + x) - x / ((1 + x) * M_LN2); }
static void init(void) { if (ready) return; LP0 = log(psi(1e-6)); double L1 = log(psi(1e12)); LPD = (L1 - LP0) / (NT - 1);
    for (int i = 0; i < NT; i++) { double t = LP0 + i * LPD, lo = log(1e-7), hi = log(1e13); for (int j = 0; j < 80; j++) { double m = (lo + hi) / 2; if (log(psi(exp(m))) < t) lo = m; else hi = m; } XT[i] = (lo + hi) / 2; } ready = 1; }
static double xinv(double p) { double u = (log(p) - LP0) / LPD; if (u <= 0) return exp(XT[0]); if (u >= NT - 1) return exp(XT[NT - 1]); int i = (int)u; return exp(XT[i] + (u - i) * (XT[i + 1] - XT[i])); }
typedef struct { int j; double tv, left, val; } Ch;
/* par: v, Pf, Ph, lam, B, U, T, Tb, W, ga, gb, dh2, dt, fx */
int coupled(int M, int K, const double *X, const double *Y, const double *w, const int *start, const int *tour, double hx, double hy, const double *par, int policy, double b, double th, double *out) {
    init(); double v = par[0], Pf = par[1], Ph = par[2], lam = par[3], B = par[4], U = par[5], T = par[6], Tb = par[7], W = par[8], ga = par[9], gb = par[10], dh2 = par[11], dt = par[12], b1 = par[13], fx = par[14];
    double Eb = U / K; double *last = calloc(M, 8), *g = calloc(M, 8), *td = calloc(M, 8), *acc = calloc(M, 8), *gc = calloc(M, 8), *tc = calloc(M, 8), *ac = calloc(M, 8);
    int cap = 4096; Ch **q = malloc(K * sizeof *q); int *qh = calloc(K, sizeof(int)), *qt = calloc(K, sizeof(int)); for (int k = 0; k < K; k++) q[k] = malloc(cap * sizeof(Ch));
    double x[64], y[64], E[64], left[64], got[64], tarr[64], Vk[64], Gk[64], Wk[64], Rb[64], Jk[64]; int mode[64], cur[64], ptr[64]; /* mode 0 fly to cur, 1 hover, 2 return */
    double Ca = phi((policy == 4 ? 1.0 : 0.5) * W, ga), hov = 0, fly = 0, com = 0, bs = 0, busyb = 0, both = 0, na = 0, suma = 0; int nv = 0, nland = 0;
    for (int k = 0; k < K; k++) { x[k] = hx; y[k] = hy; E[k] = Eb; ptr[k] = 0; mode[k] = 2; Rb[k] = phi(0.5 * W, gb); Jk[k] = 0; for (int i = start[k]; i < start[k + 1]; i++) Jk[k] += w[tour[i]] * 3000.0; }
#define DEL(j, t, tv) do { if (tv > g[j]) { double a0 = td[j] > Tb ? td[j] : Tb, a1 = (t) > Tb ? (t) : Tb; if (a1 > T) a1 = T; if (a1 > a0) acc[j] += (a1 * a1 - a0 * a0) / 2 - g[j] * (a1 - a0); td[j] = (t); g[j] = tv; } } while (0)
#define COL(j, t) do { double a0 = tc[j] > Tb ? tc[j] : Tb, a1 = (t) > Tb ? (t) : Tb; if (a1 > T) a1 = T; if (a1 > a0) ac[j] += (a1 * a1 - a0 * a0) / 2 - gc[j] * (a1 - a0); tc[j] = (t); gc[j] = (t); } while (0)
    for (double t = 0; t < T; t += dt) {
        for (int k = 0; k < K; k++) if (mode[k] == 2 && hypot(x[k] - hx, y[k] - hy) < 1e-6) {          /* at the depot: land, deliver, relaunch */
            for (int i = qh[k]; i < qt[k]; i++) DEL(q[k][i].j, t, q[k][i].tv); qh[k] = qt[k] = 0; E[k] = Eb; nland++;
            int n = start[k + 1] - start[k], c = 0; cur[k] = -1;
            for (; c < n; c++) { int j = tour[start[k] + ptr[k]]; double d = hypot(X[j] - hx, Y[j] - hy); if (2 * d / v * Pf + Ph * B / Ca <= Eb) { cur[k] = j; mode[k] = 0; break; } ptr[k] = (ptr[k] + 1) % n; } }
        /* demand */
        int m = 0, n = 0; double A = 0; for (int k = 0; k < K; k++) { if (mode[k] == 1) { m++; A += policy == 5 ? th * left[k] : th * Jk[k] * (1 + b1) / fx / Ca; } if (qt[k] > qh[k]) { n++; double s = 0; for (int i = qh[k]; i < qt[k]; i++) s += policy == 5 ? q[k][i].left : q[k][i].val; Vk[k] = policy == 5 ? s : s / Rb[k];
                double d2 = (x[k] - hx) * (x[k] - hx) + (y[k] - hy) * (y[k] - hy); Gk[k] = gb * (1e6 + dh2) / (d2 + dh2); } Wk[k] = 0; }
        double Wa = b * W, Wb = (1 - b) * W;
        if (policy == 4) { Wa = Wb = W; } else if (policy >= 1) { if (!n) { Wa = W; Wb = 0; } else if (!m) { Wa = 0; Wb = W; } }
        if (policy == 2 && n) { double lo = -80, hi = 80; for (int it = 0; it < 45; it++) { double mu = exp((lo + hi) / 2), s = m ? ga / xinv(mu / A) : 0; for (int k = 0; k < K; k++) if (qt[k] > qh[k]) s += Gk[k] / xinv(mu / Vk[k]); if (s > W) lo = (lo + hi) / 2; else hi = (lo + hi) / 2; }
            double mu = exp((lo + hi) / 2), s = 0; Wa = m ? ga / xinv(mu / A) : 0; s = Wa; for (int k = 0; k < K; k++) if (qt[k] > qh[k]) { Wk[k] = Gk[k] / xinv(mu / Vk[k]); s += Wk[k]; } Wa *= W / s; for (int k = 0; k < K; k++) Wk[k] *= W / s; }
        else { if ((policy == 3 || policy == 5) && n && m) { double lo = 1e-6, hi = 1 - 1e-6; for (int it = 0; it < 30; it++) { double c1 = lo + .382 * (hi - lo), c2 = lo + .618 * (hi - lo), f1 = A * phi(c1 * W, ga), f2 = A * phi(c2 * W, ga); for (int k = 0; k < K; k++) if (qt[k] > qh[k]) { f1 += Vk[k] * phi((1 - c1) * W / n, Gk[k]); f2 += Vk[k] * phi((1 - c2) * W / n, Gk[k]); } if (f1 > f2) hi = c2; else lo = c1; } Wa = (lo + hi) / 2 * W; Wb = W - Wa; }
            for (int k = 0; k < K; k++) if (qt[k] > qh[k]) Wk[k] = Wb / n; }
        double C = phi(Wa, ga); if (m) { Ca += 0.002 * (C - Ca); } if (t > Tb) { if (n) busyb += dt; if (m) bs += dt; if (n && m) { both += dt; suma += Wa / W; na++; } }
        /* backhaul */
        for (int k = 0; k < K; k++) if (qt[k] > qh[k]) { double r = phi(Wk[k], Gk[k]), c = r * dt, tt = t; Rb[k] += 0.002 * (r - Rb[k]); while (qh[k] < qt[k] && c > 0) { Ch *h = &q[k][qh[k]]; if (h->left <= c) { tt += h->left / r; c -= h->left; DEL(h->j, tt, h->tv); qh[k]++; } else { h->left -= c; c = 0; } } if (qh[k] == qt[k]) qh[k] = qt[k] = 0; }
        /* motion and upload; a step may contain several phases */
        for (int k = 0; k < K; k++) { double r = dt; int guard = 0; while (r > 1e-9 && guard++ < 50) {
                if (mode[k] == 1) { int j = cur[k]; double home = hypot(x[k] - hx, y[k] - hy) / v * Pf, tb = E[k] > home ? (E[k] - home) / Ph : 0, tu = C > 0 ? left[k] / C : 1e18, s = fmin(r, fmin(tu, tb)); left[k] -= s * C; got[k] += s * C; E[k] -= s * Ph; r -= s; if (t > Tb) hov += s;
                    if (s >= tu - 1e-12 || s >= tb - 1e-12) { if (got[k] > 0) { if (qt[k] >= cap) { if (!qh[k]) return 1; memmove(q[k], q[k] + qh[k], (qt[k] - qh[k]) * sizeof(Ch)); qt[k] -= qh[k]; qh[k] = 0; } Ch *h = &q[k][qt[k]++]; h->j = j; h->tv = tarr[k]; h->left = got[k]; h->val = w[j] * (tarr[k] - last[j]); COL(j, tarr[k]); last[j] = tarr[k]; nv++; }
                        int n2 = start[k + 1] - start[k]; ptr[k] = (ptr[k] + 1) % n2; int c = 0, nx = -1; for (; c < n2; c++) { int jj = tour[start[k] + ptr[k]]; double d0 = hypot(X[jj] - hx, Y[jj] - hy); if (2 * d0 / v * Pf + Ph * B / Ca <= Eb) { nx = jj; break; } ptr[k] = (ptr[k] + 1) % n2; }
                        if (nx < 0) mode[k] = 2; else { double d1 = hypot(X[nx] - x[k], Y[nx] - y[k]), d0 = hypot(X[nx] - hx, Y[nx] - hy), bt = fmin(B, lam * (t + d1 / v - last[nx])); if ((d1 + d0) / v * Pf + Ph * bt / Ca <= E[k]) { cur[k] = nx; mode[k] = 0; if (nx == j) { E[k] -= r * Ph; r = 0; } } else mode[k] = 2; } } }   /* only one sensor left: next visit in the next step */
                else { double tx = mode[k] == 0 ? X[cur[k]] : hx, ty = mode[k] == 0 ? Y[cur[k]] : hy, d = hypot(tx - x[k], ty - y[k]), s = fmin(r, d / v); if (d > 1e-12) { x[k] += (tx - x[k]) * s * v / d; y[k] += (ty - y[k]) * s * v / d; } E[k] -= s * Pf; r -= s; if (t > Tb) fly += s;
                    if (d - s * v < 1e-6) { x[k] = tx; y[k] = ty; if (mode[k] == 0) { double ta = t + dt - r; int j = cur[k]; mode[k] = 1; tarr[k] = ta; left[k] = fmin(B, lam * (ta - last[j])); got[k] = 0; } else break; } } }
            }
        if (((long)(t / dt)) % 512 == 0 && t > Tb / 2) for (int k = 0; k < K; k++) { double s = 0; int nn = start[k + 1] - start[k]; for (int i = start[k]; i < start[k + 1]; i++) { int j = tour[i]; s += w[j] * (t - last[j]); } if (nn) Jk[k] += 0.05 * (s - Jk[k]); }
    }
    double J = 0, Jc = 0; for (int j = 0; j < M; j++) { double a0 = td[j] > Tb ? td[j] : Tb; if (T > a0) acc[j] += (T * T - a0 * a0) / 2 - g[j] * (T - a0); a0 = tc[j] > Tb ? tc[j] : Tb; if (T > a0) ac[j] += (T * T - a0 * a0) / 2 - gc[j] * (T - a0); J += w[j] * acc[j]; Jc += w[j] * ac[j]; }
    out[0] = J / (T - Tb); out[1] = Jc / (T - Tb); out[2] = hov / (T - Tb) / K; out[3] = bs / (T - Tb); out[4] = busyb / (T - Tb); out[5] = both / (T - Tb); out[6] = na ? suma / na : 0; out[7] = nv; out[8] = nland;
    for (int k = 0; k < K; k++) free(q[k]); free(q); free(qh); free(qt); free(last); free(g); free(td); free(acc); free(gc); free(tc); free(ac); return 0;
}
