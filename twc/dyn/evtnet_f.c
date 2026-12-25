/* Fading version of evtnet.c (25 Dec 2026): backhaul and interference of several stations on flight traces of the main event simulator, 1 s grid. Written separately from network_f.c: other random generator (xoshiro + Box-Muller), shadowing kept in
   natural-log units and advanced on the trace, Rician average from the table interpolated in ln y. sv: upload shadowing factor of every visit (drawn in Python). Outputs as evtnet.c.   Build: gcc -O3 -march=native -shared -fPIC -o libevtnet_f.so evtnet_f.c -lm */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
static uint64_t S4[4]; static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t nxt(void) { uint64_t r = rotl(S4[1] * 5, 7) * 9, t = S4[1] << 17; S4[2] ^= S4[0]; S4[3] ^= S4[1]; S4[1] ^= S4[2]; S4[0] ^= S4[3]; S4[2] ^= t; S4[3] = rotl(S4[3], 45); return r; }
static double gauss(void) { double u = ((nxt() >> 11) + .5) * 0x1p-53, v = (nxt() >> 11) * 0x1p-53; return sqrt(-2 * log(u)) * sin(2 * M_PI * v); }
static double ric(const double *tab, double y, double kdb) { double a = (log(y) / M_LN10 + 4) / .01, b = (kdb - 5) / .5; if (a <= 0) return y / M_LN2; if (a >= 1400) return log2(1 + y); if (b < 0) b = 0; if (b > 20) b = 20; int i = a, j = b < 20 ? (int)b : 19; double s = a - i, t = b - j; return (1 - t) * ((1 - s) * tab[j * 1401 + i] + s * tab[j * 1401 + i + 1]) + t * ((1 - s) * tab[(j + 1) * 1401 + i] + s * tab[(j + 1) * 1401 + i + 1]); }
int evtnet_f(int K, int nt, double dt, int G, int S, const float *x, const float *y, const int *st, const int *act, const double *hx, const double *hy, const int *use, double w, double ga, double gb, double href2, double hu2, double gx, const int *v0, const double *te, const double *bits, const double *land, const double *sv, double sdb, unsigned long seed, const double *tab, double *rbar, double *tdel) {
    int *nA = calloc(G, 4), *nB = calloc(G, 4), *qh = calloc(K, 4), *qa = calloc(K, 4), *nq = calloc(G, 4); double *left = calloc(K, 8), *cnt = calloc(v0[K] + 1, 8), *sum = calloc(v0[K] + 1, 8), *L = calloc(K * G, 8), *F = calloc(K * G, 8), *rate = calloc(K, 8), sn = sdb * M_LN10 / 10;
    for (int i = 0; i < 4; i++) S4[i] = (seed + 1) * 0x9e3779b97f4a7c15ULL * (2 * i + 3) + i; for (int i = 0; i < 20; i++) nxt();
    for (int i = 0; i < K * G; i++) { L[i] = sn * gauss(); F[i] = exp(L[i]); }
    for (int g = 0; g < G; g++) for (int s = 0; s < S; s++) { nA[g] += use[g * S + s] == 1; nB[g] += use[g * S + s] == 2; }
    for (int k = 0; k < K; k++) { qh[k] = qa[k] = v0[k]; for (int v = v0[k]; v < v0[k + 1]; v++) tdel[v] = land[v]; }
#define X(k) x[(long)(k) * nt + t]
#define Y(k) y[(long)(k) * nt + t]
    for (int t = 0; t < nt; t++) { double now = t * dt; for (int g = 0; g < G; g++) nq[g] = 0;
        if (t && sn > 0) for (int k = 0; k < K; k++) { double m = hypot(X(k) - x[(long)k * nt + t - 1], Y(k) - y[(long)k * nt + t - 1]); if (m < 1e-6) continue; double r = exp(-m / 50); for (int g = 0; g < G; g++) { L[k * G + g] = r * L[k * G + g] + sn * sqrt(1 - r * r) * gauss(); F[k * G + g] = exp(L[k * G + g]); } }
        for (int k = 0; k < K; k++) { while (qa[k] < v0[k + 1] && te[qa[k]] <= now) { if (qa[k] == qh[k]) left[k] = bits[qa[k]]; qa[k]++; } while (qh[k] < qa[k] && land[qh[k]] <= now) { qh[k]++; if (qh[k] < qa[k]) left[k] = bits[qh[k]]; } nq[st[k]] += qa[k] > qh[k]; }
        for (int k = 0; k < K; k++) { int g = st[k]; rate[k] = 0;
            if (qa[k] > qh[k] && nB[g]) { double r = 0, d2 = pow(X(k) - hx[g], 2) + pow(Y(k) - hy[g], 2), kdb = 5 + 10 * (1 - atan(sqrt(d2 / href2)) / M_PI_2), p = F[k * G + g] * nq[g] * gb * (1e6 + href2) / (d2 + href2) / (nB[g] * w);
                for (int s = 0; s < S; s++) if (use[g * S + s] == 2) { double I = 1; for (int m = 0; m < K; m++) { int j = st[m]; if (j == g) continue; double e2 = pow(X(m) - hx[g], 2) + pow(Y(m) - hy[g], 2); int u = use[j * S + s]; if (u == 2 && qa[m] > qh[m]) I += F[m * G + g] * gb * (1e6 + href2) / (e2 + href2) / (nB[j] * w); else if (u == 1 && act[(long)m * nt + t] >= 0) I += gx * ga * hu2 / (e2 + hu2) / (nA[j] * w); } r += w * ric(tab, p / I, kdb); }
                rate[k] = r / nq[g]; }
            int a = act[(long)k * nt + t]; if (a >= 0) { double r = 0; for (int s = 0; s < S; s++) if (use[g * S + s] == 1) { double I = 1; for (int m = 0; m < K; m++) if (m != k) { int j = st[m], u = use[j * S + s]; double e2 = pow(X(m) - X(k), 2) + pow(Y(m) - Y(k), 2); if (e2 < 1e4) e2 = 1e4; if (u == 2 && j != g && qa[m] > qh[m]) I += gb * 1e6 / e2 / (nB[j] * w); else if (u == 1 && act[(long)m * nt + t] >= 0) I += ga * hu2 / (e2 + hu2) / (nA[j] * w); } r += w * ric(tab, sv[a] * ga / (nA[g] * w) / I, 15); } sum[a] += r; cnt[a]++; } }
        for (int k = 0; k < K; k++) { double c = rate[k] * dt, tt = now; while (qh[k] < qa[k] && c > 0) { if (left[k] <= c) { tt += left[k] / rate[k]; c -= left[k]; if (tt < tdel[qh[k]]) tdel[qh[k]] = tt; qh[k]++; if (qh[k] < qa[k]) left[k] = bits[qh[k]]; } else { left[k] -= c; c = 0; } } } }
    for (int v = 0; v < v0[K]; v++) rbar[v] = cnt[v] ? sum[v] / cnt[v] : -1;
    free(nA); free(nB); free(qh); free(qa); free(nq); free(left); free(cnt); free(sum); free(L); free(F); free(rate); return 0; }
