/* QUEUE-PRICE CHECK VERSION of network.c (generated 25 Dec 2026): identical simulation; the output P is the derivative WITH coupling: when a queue empties, the moment shifts with the rates and the other queues gain rate for that time (theory 10bc).
   Several ground stations that reuse one band (25 Dec 2026, exploratory). All stations are simulated together in steps of dt, so interference is instantaneous.
   Band W = S slices of width w. Band map: use[g*S+s] = 0 unused, 1 access, 2 backhaul at station g. Links spread their power evenly over their slices.
   Access: sensor -> hovering UAV, ga = SNR x Hz at hover height HU. Backhaul: UAV -> own station, equal shares of the station's backhaul slices among its UAVs with queued data, gb = SNR x Hz at 1 km.
   Interference on a slice (power over noise density): (a) at a hovering UAV: backhaul of UAVs of other stations and sensors uploading to any other UAV; (b) at a station: backhaul of UAVs of other stations and
   sensors uploading at other stations (ground path, extra loss GX). Averaged over the interferer's own slices.
   UAVs: one territory each, fixed cyclic tour, position in the tour kept over landings, landed UAV replaced at once, sortie energy Eb[g]. As dyn/coupled.c (policy 0) when G = 1.
   Prices read from the same run, per station: time shares (tour, hover, commute), age at collection and at the station, P = d(age integral)/d ln(backhaul rate) from the delivered chunks
   (time since the start of the queue's busy period, weighted by the age drop at the delivery), and the part of the delay penalty of chunks delivered by landing.
   uo (K x 10), per UAV: hours touring, hovering, commuting; age at station and at collection of its territory; P; P of landings; energy left at landing over energy taken; time of the tour legs skipped by going home; landings.
   Build: gcc -O3 -march=native -shared -fPIC -o libnetwork.so network.c -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define KM 40
#define SM 24
#define GM 8
typedef struct { int j; double tv, left, tq; } Ch;
static inline double l2(double x) { return log2(1 + x); }
/* par: v Pf Ph lam B T Tb W ga gb dh2 dt HU2 GX MB MA (rate multipliers of backhaul and access, for derivative checks); snap: ns snapshots of K x 4 (x, y, hovering, queued) */
static void bh(int K, int G, int S, const int *st, const int *use, const int *nb, const int *busy, const double *x, const double *y, const double *HX, const double *HY, double gb, double dh2, double ws, double mb, const double IS[GM][GM], double *R) {
    int nq[GM] = {0}; double IB[GM][GM] = {{0}}; for (int k = 0; k < K; k++) nq[st[k]] += busy[k];
    for (int m = 0; m < K; m++) { int j = st[m]; if (busy[m] && nb[j]) for (int i = 0; i < G; i++) if (i != j) { double d2 = pow(x[m] - HX[i], 2) + pow(y[m] - HY[i], 2); IB[i][j] += gb * (1e6 + dh2) / (d2 + dh2) / (nb[j] * ws); } }
    for (int k = 0; k < K; k++) { int i = st[k]; R[k] = 0; if (!busy[k] || !nb[i]) continue; double d2 = pow(x[k] - HX[i], 2) + pow(y[k] - HY[i], 2), G0 = nq[i] * gb * (1e6 + dh2) / (d2 + dh2) / (nb[i] * ws), r = 0;
        for (int s = 0; s < S; s++) if (use[i * S + s] == 2) { double I = 0; for (int j = 0; j < G; j++) if (j != i) { int u = use[j * S + s]; I += u == 2 ? IB[i][j] : u == 1 ? IS[i][j] : 0; } r += l2(G0 / (1 + I)); } R[k] = mb * r * ws / nq[i]; } }
int network_q(int M, int K, int G, int S, const double *X, const double *Y, const double *w, const int *st, const int *start, const int *tour, const double *HX, const double *HY, const double *Eb, const int *use, const double *par, int ns, double *snap, double *out, double *uo) {
    double v = par[0], Pf = par[1], Ph = par[2], lam = par[3], B = par[4], T = par[5], Tb = par[6], W = par[7], ga = par[8], gb = par[9], dh2 = par[10], dt = par[11], hu2 = par[12], gx = par[13], mb = par[14], ma = par[15], ws = W / S;
    if (K > KM || S > SM || G > GM) return 2;
    double *last = calloc(M, 8), *g = calloc(M, 8), *td = calloc(M, 8), *acc = calloc(M, 8), *gc = calloc(M, 8), *tc = calloc(M, 8), *ac = calloc(M, 8); int cap = 4096; Ch *q[KM]; int qh[KM] = {0}, qt[KM] = {0}; for (int k = 0; k < K; k++) q[k] = malloc(cap * sizeof(Ch));
    double x[KM], y[KM], E[KM], left[KM], got[KM], tarr[KM], C[KM], R[KM], bs[KM], work[KM], Ca[GM], hov[GM] = {0}, fly[GM] = {0}, com[GM] = {0}, P[GM] = {0}, PL[GM] = {0}, act[GM] = {0}, sC[GM] = {0}, sR[GM] = {0}, tot[GM] = {0}, land[GM] = {0}; int mode[KM], cur[KM], ptr[KM], first[KM], lj[KM], na[GM] = {0}, nb[GM] = {0}, KG[GM] = {0};
    for (int i = 0; i < G; i++) for (int s = 0; s < S; s++) { na[i] += use[i * S + s] == 1; nb[i] += use[i * S + s] == 2; } for (int i = 0; i < G; i++) { if (!na[i]) return 3; Ca[i] = ma * na[i] * ws * l2(ga / (na[i] * ws)); }
    for (int k = 0; k < K; k++) { x[k] = HX[st[k]]; y[k] = HY[st[k]]; E[k] = Eb[st[k]]; mode[k] = 2; ptr[k] = 0; bs[k] = 0; work[k] = 0; first[k] = 1; lj[k] = -1; KG[st[k]]++; }
#define DEL(j, t, tv) do { if (tv > g[j]) { double a0 = td[j] > Tb ? td[j] : Tb, a1 = (t) > Tb ? (t) : Tb; if (a1 > T) a1 = T; if (a1 > a0) acc[j] += (a1 * a1 - a0 * a0) / 2 - g[j] * (a1 - a0); td[j] = (t); g[j] = tv; } } while (0)
#define COL(j, t) do { double a0 = tc[j] > Tb ? tc[j] : Tb, a1 = (t) > Tb ? (t) : Tb; if (a1 > T) a1 = T; if (a1 > a0) ac[j] += (a1 * a1 - a0 * a0) / 2 - gc[j] * (a1 - a0); tc[j] = (t); gc[j] = (t); } while (0)
    double AJ[KM] = {0};
    long step = 0, nst = (long)(T / dt), sb = (long)(Tb / dt), every = ns ? (nst - sb) / ns : nst + 1; int is = 0;
    for (double t = 0; t < T; t += dt, step++) { int on = t > Tb;
        for (int k = 0; k < K; k++) { int i = st[k]; if (mode[k] == 2 && hypot(x[k] - HX[i], y[k] - HY[i]) < 1e-6) {
            for (int a = qh[k]; a < qt[k]; a++) { int j = q[k][a].j; if (on && q[k][a].tv > g[j]) uo[k * 10 + 6] += w[j] * (t - q[k][a].tq) * (q[k][a].tv - g[j]); if (on && q[k][a].tv > g[j]) PL[i] += w[j] * (t - q[k][a].tq) * (q[k][a].tv - g[j]); DEL(j, t, q[k][a].tv); } qh[k] = qt[k] = 0; if (on) { land[i]++; uo[k * 10 + 7] += E[k] / Eb[i]; } E[k] = Eb[i];
            int n = start[k + 1] - start[k], c = 0; cur[k] = -1; first[k] = 1;
            for (; c < n; c++) { int j = tour[start[k] + ptr[k]]; double d = hypot(X[j] - HX[i], Y[j] - HY[i]); if (2 * d / v * Pf + Ph * B / Ca[i] <= Eb[i]) { cur[k] = j; mode[k] = 0; if (on) { uo[k * 10 + 9]++; if (lj[k] >= 0) uo[k * 10 + 8] += hypot(X[j] - X[lj[k]], Y[j] - Y[lj[k]]) / v; } break; } ptr[k] = (ptr[k] + 1) % n; } } }
        int nq[GM] = {0}; for (int k = 0; k < K; k++) nq[st[k]] += qt[k] > qh[k];
        /* interference sums per interfering station: victim station i <- station j */
        int ended[KM] = {0}, ne = 0; double sh[KM], x0_[KM], y0_[KM]; memcpy(x0_, x, sizeof x0_); memcpy(y0_, y, sizeof y0_); int bz[KM]; for (int k = 0; k < K; k++) bz[k] = qt[k] > qh[k]; double IB[GM][GM], IS[GM][GM]; for (int i = 0; i < G; i++) for (int j = 0; j < G; j++) { IB[i][j] = IS[i][j] = 0; }
        for (int m = 0; m < K; m++) { int j = st[m]; if (qt[m] > qh[m] && nb[j]) for (int i = 0; i < G; i++) if (i != j) { double d2 = (x[m] - HX[i]) * (x[m] - HX[i]) + (y[m] - HY[i]) * (y[m] - HY[i]); IB[i][j] += gb * (1e6 + dh2) / (d2 + dh2) / (nb[j] * ws); }
            if (mode[m] == 1) for (int i = 0; i < G; i++) if (i != j) { double d2 = (x[m] - HX[i]) * (x[m] - HX[i]) + (y[m] - HY[i]) * (y[m] - HY[i]); IS[i][j] += gx * ga * hu2 / (d2 + hu2) / (na[j] * ws); } }
        double SN[GM][SM]; for (int i = 0; i < G; i++) for (int s = 0; s < S; s++) { double I = 0; if (use[i * S + s] == 2) for (int j = 0; j < G; j++) if (j != i) { int u = use[j * S + s]; I += u == 2 ? IB[i][j] : u == 1 ? IS[i][j] : 0; } SN[i][s] = 1 / (1 + I); }
        for (int k = 0; k < K; k++) { int i = st[k]; C[k] = R[k] = 0;
            if (qt[k] > qh[k] && nb[i]) { double d2 = (x[k] - HX[i]) * (x[k] - HX[i]) + (y[k] - HY[i]) * (y[k] - HY[i]), G0 = nq[i] * gb * (1e6 + dh2) / (d2 + dh2) / (nb[i] * ws), r = 0; for (int s = 0; s < S; s++) if (use[i * S + s] == 2) r += l2(G0 * SN[i][s]); R[k] = mb * r * ws / nq[i]; }
            if (mode[k] == 1) { double UB[GM] = {0}, US[GM] = {0}; for (int m = 0; m < K; m++) if (m != k) { int j = st[m]; double d2 = (x[m] - x[k]) * (x[m] - x[k]) + (y[m] - y[k]) * (y[m] - y[k]); if (d2 < 1e4) d2 = 1e4;
                    if (j != i && qt[m] > qh[m] && nb[j]) UB[j] += gb * 1e6 / d2 / (nb[j] * ws); if (mode[m] == 1) US[j] += ga * hu2 / (d2 + hu2) / (na[j] * ws); }
                double G0 = ga / (na[i] * ws), r = 0; for (int s = 0; s < S; s++) if (use[i * S + s] == 1) { double I = 0; for (int j = 0; j < G; j++) { int u = use[j * S + s]; I += u == 2 ? UB[j] : u == 1 ? US[j] : 0; } r += l2(G0 / (1 + I)); } C[k] = ma * r * ws; Ca[i] += 0.002 * (C[k] - Ca[i]);
                if (on) { sC[i] += 1 / fmax(C[k], 1); na[i] += 0; } } }
        if (on) for (int k = 0; k < K; k++) { int i = st[k]; if (qt[k] > qh[k]) { act[i] += dt; sR[i] += R[k]; } tot[i] += dt; }
        if (ns && step >= sb && (step - sb) % every == every / 2 && is < ns) { for (int k = 0; k < K; k++) { double *z = snap + (is * K + k) * 4; z[0] = x[k]; z[1] = y[k]; z[2] = mode[k] == 1; z[3] = qt[k] > qh[k]; } is++; }
        for (int k = 0; k < K; k++) if (qt[k] > qh[k]) { double r = R[k], c = r * dt, tt = t; int i = st[k]; if (r <= 0) continue;
            while (qh[k] < qt[k] && c > 0) { Ch *h = &q[k][qh[k]]; if (h->left <= c) { tt += h->left / r; c -= h->left; work[k] += h->left; if (tt > Tb && h->tv > g[h->j]) { double z = w[h->j] * (work[k] + AJ[k]) / r * (h->tv - g[h->j]); P[i] += z; uo[k * 10 + 5] += z; } DEL(h->j, tt, h->tv); qh[k]++; } else { h->left -= c; work[k] += c; c = 0; } } if (qh[k] == qt[k]) { qh[k] = qt[k] = 0; ended[ne++] = k; sh[k] = (work[k] + AJ[k]) / r; work[k] = 0; AJ[k] = 0; } }
        for (int a = 0; a < ne; a++) { int m = ended[a]; double R0[KM], R1[KM]; bh(K, G, S, st, use, nb, bz, x0_, y0_, HX, HY, gb, dh2, ws, mb, IS, R0); bz[m] = 0; bh(K, G, S, st, use, nb, bz, x0_, y0_, HX, HY, gb, dh2, ws, mb, IS, R1); for (int k = 0; k < K; k++) if (bz[k] && qt[k] > qh[k]) AJ[k] += sh[m] * (R1[k] - R0[k]); }
        for (int k = 0; k < K; k++) { int i = st[k]; double r = dt; int guard = 0; while (r > 1e-9 && guard++ < 50) {
                if (mode[k] == 1) { int j = cur[k]; double home = hypot(x[k] - HX[i], y[k] - HY[i]) / v * Pf, tb = E[k] > home ? (E[k] - home) / Ph : 0, Ck = C[k] > 0 ? C[k] : Ca[i], tu = left[k] / Ck, s = fmin(r, fmin(tu, tb)); left[k] -= s * Ck; got[k] += s * Ck; E[k] -= s * Ph; r -= s; if (on) { hov[i] += s; uo[k * 10 + 1] += s; }
                    if (s >= tu - 1e-12 || s >= tb - 1e-12) { if (got[k] > 0) { if (qt[k] >= cap) { if (!qh[k]) return 1; memmove(q[k], q[k] + qh[k], (qt[k] - qh[k]) * sizeof(Ch)); qt[k] -= qh[k]; qh[k] = 0; } if (qt[k] == qh[k]) work[k] = AJ[k] = 0; Ch *h = &q[k][qt[k]++]; h->j = j; h->tv = tarr[k]; h->tq = t + dt - r; h->left = got[k]; COL(j, tarr[k]); last[j] = tarr[k]; lj[k] = j; }
                        int n2 = start[k + 1] - start[k]; ptr[k] = (ptr[k] + 1) % n2; int c = 0, nx = -1; for (; c < n2; c++) { int jj = tour[start[k] + ptr[k]]; double d0 = hypot(X[jj] - HX[i], Y[jj] - HY[i]); if (2 * d0 / v * Pf + Ph * B / Ca[i] <= Eb[i]) { nx = jj; break; } ptr[k] = (ptr[k] + 1) % n2; }
                        if (nx < 0) mode[k] = 2; else { double d1 = hypot(X[nx] - x[k], Y[nx] - y[k]), d0 = hypot(X[nx] - HX[i], Y[nx] - HY[i]), bt = fmin(B, lam * (t + d1 / v - last[nx])); if ((d1 + d0) / v * Pf + Ph * bt / Ca[i] <= E[k]) { cur[k] = nx; mode[k] = 0; first[k] = 0; if (nx == j) { E[k] -= r * Ph; if (on) { hov[i] += r; uo[k * 10 + 1] += r; } r = 0; } } else mode[k] = 2; } } }
                else { double tx = mode[k] == 0 ? X[cur[k]] : HX[i], ty = mode[k] == 0 ? Y[cur[k]] : HY[i], d = hypot(tx - x[k], ty - y[k]), s = fmin(r, d / v); if (d > 1e-12) { x[k] += (tx - x[k]) * s * v / d; y[k] += (ty - y[k]) * s * v / d; } E[k] -= s * Pf; r -= s; if (on) { if (mode[k] == 2 || first[k]) { com[i] += s; uo[k * 10 + 2] += s; } else { fly[i] += s; uo[k * 10] += s; } }
                    if (d - s * v < 1e-6) { x[k] = tx; y[k] = ty; if (mode[k] == 0) { double ta = t + dt - r; int j = cur[k]; mode[k] = 1; tarr[k] = ta; left[k] = fmin(B, lam * (ta - last[j])); got[k] = 0; if (C[k] <= 0) C[k] = Ca[i]; } else break; } } } }
    }
    double SL[KM], SE[KM]; for (int k = 0; k < K; k++) { SL[k] = uo[k * 10 + 6]; SE[k] = uo[k * 10 + 7]; }
    for (int k = 0; k < K; k++) { double *o = uo + k * 10; o[3] = o[4] = 0; for (int a = start[k]; a < start[k + 1]; a++) { int j = tour[a]; double a0 = td[j] > Tb ? td[j] : Tb, z = acc[j]; if (T > a0) z += (T * T - a0 * a0) / 2 - g[j] * (T - a0); o[3] += w[j] * z / (T - Tb); a0 = tc[j] > Tb ? tc[j] : Tb; z = ac[j]; if (T > a0) z += (T * T - a0 * a0) / 2 - gc[j] * (T - a0); o[4] += w[j] * z / (T - Tb); } o[5] /= T - Tb; o[6] = SL[k] / (T - Tb); o[7] = SE[k]; }
    int own[4096]; if (M > 4096) return 4; memset(own, -1, sizeof own); for (int k = 0; k < K; k++) for (int a = start[k]; a < start[k + 1]; a++) own[tour[a]] = st[k];
    int nf = 13; memset(out, 0, G * nf * 8); double H = T - Tb;
    for (int j = 0; j < M; j++) { int i = own[j]; if (i < 0) continue; double a0 = td[j] > Tb ? td[j] : Tb; if (T > a0) acc[j] += (T * T - a0 * a0) / 2 - g[j] * (T - a0); a0 = tc[j] > Tb ? tc[j] : Tb; if (T > a0) ac[j] += (T * T - a0 * a0) / 2 - gc[j] * (T - a0); out[i * nf] += w[j] * acc[j] / H; out[i * nf + 1] += w[j] * ac[j] / H; }
    for (int i = 0; i < G; i++) { double *o = out + i * nf; double z = hov[i] + fly[i] + com[i]; o[2] = fly[i] / z; o[3] = hov[i] / z; o[4] = com[i] / z; o[5] = P[i] / H; o[6] = PL[i] / H; o[7] = act[i] / tot[i]; o[8] = Ca[i]; o[9] = act[i] > 0 ? sR[i] * dt / act[i] : 0; o[10] = land[i]; o[11] = KG[i]; }
    for (int j = 0; j < M; j++) if (own[j] >= 0 && gc[j] <= Tb / 2) out[own[j] * nf + 12]++; /* sensors not collected from since well before the end of the burn-in: out of reach */
    for (int k = 0; k < K; k++) free(q[k]); free(last); free(g); free(td); free(acc); free(gc); free(tc); free(ac); return 0;
}
