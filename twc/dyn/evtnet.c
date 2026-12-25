/* Backhaul and interference of several stations on flight traces of the main event simulator (dyn_env.DynSim). Written from the model description, not from dyn/network.c; time grid dt (1 s), whole-trace positions.
   Outputs: mean upload rate of every visit (rbar) and delivery time of every visit (tdel; landing = everything still queued). Build: gcc -O3 -march=native -shared -fPIC -o libevtnet.so evtnet.c -lm */
#include <math.h>
#include <stdlib.h>
/* K UAVs, nt grid points; x,y: K x nt; st: station; act: K x nt index of the visit in progress or -1; air: K x nt; visits of UAV k: v0[k]..v0[k+1]-1 in time order with end of upload te, bits; land: next landing after te */
int evtnet(int K, int nt, double dt, int G, int S, const float *x, const float *y, const int *st, const int *act, const double *hx, const double *hy, const int *use, double w, double ga, double gb, double href2, double hu2, double gx, const int *v0, const double *te, const double *bits, const double *land, double *rbar, double *tdel) {
    int *nA = calloc(G, 4), *nB = calloc(G, 4), *qh = calloc(K, 4), *qa = calloc(K, 4); double *left = calloc(K, 8), *cnt = calloc(v0[K] + 1, 8), *sum = calloc(v0[K] + 1, 8);
    for (int g = 0; g < G; g++) for (int s = 0; s < S; s++) { nA[g] += use[g * S + s] == 1; nB[g] += use[g * S + s] == 2; }
    for (int k = 0; k < K; k++) { qh[k] = qa[k] = v0[k]; for (int v = v0[k]; v < v0[k + 1]; v++) tdel[v] = land[v]; }
    double *rate = calloc(K, 8);
    for (int t = 0; t < nt; t++) { double now = t * dt; int *nq = calloc(G, 4);
        for (int k = 0; k < K; k++) { while (qa[k] < v0[k + 1] && te[qa[k]] <= now) { if (qa[k] == qh[k]) left[k] = bits[qa[k]]; qa[k]++; } while (qh[k] < qa[k] && land[qh[k]] <= now) { qh[k]++; if (qh[k] < qa[k]) left[k] = bits[qh[k]]; } nq[st[k]] += qa[k] > qh[k]; }
#define X(k) x[(long)(k) * nt + t]
#define Y(k) y[(long)(k) * nt + t]
        for (int k = 0; k < K; k++) { int g = st[k]; rate[k] = 0;
            if (qa[k] > qh[k] && nB[g]) { double r = 0, d2 = pow(X(k) - hx[g], 2) + pow(Y(k) - hy[g], 2), p = nq[g] * gb * (1e6 + href2) / (d2 + href2) / (nB[g] * w);
                for (int s = 0; s < S; s++) if (use[g * S + s] == 2) { double I = 1; for (int m = 0; m < K; m++) { int j = st[m]; if (j == g) continue; double e2 = pow(X(m) - hx[g], 2) + pow(Y(m) - hy[g], 2); int u = use[j * S + s]; if (u == 2 && qa[m] > qh[m]) I += gb * (1e6 + href2) / (e2 + href2) / (nB[j] * w); else if (u == 1 && act[(long)m * nt + t] >= 0) I += gx * ga * hu2 / (e2 + hu2) / (nA[j] * w); } r += w * log2(1 + p / I); }
                rate[k] = r / nq[g]; }
            int a = act[(long)k * nt + t]; if (a >= 0) { double r = 0; for (int s = 0; s < S; s++) if (use[g * S + s] == 1) { double I = 1; for (int m = 0; m < K; m++) if (m != k) { int j = st[m], u = use[j * S + s]; double e2 = pow(X(m) - X(k), 2) + pow(Y(m) - Y(k), 2); if (e2 < 1e4) e2 = 1e4; if (u == 2 && j != g && qa[m] > qh[m]) I += gb * 1e6 / e2 / (nB[j] * w); else if (u == 1 && act[(long)m * nt + t] >= 0) I += ga * hu2 / (e2 + hu2) / (nA[j] * w); } r += w * log2(1 + ga / (nA[g] * w) / I); } sum[a] += r; cnt[a]++; } }
        for (int k = 0; k < K; k++) { double c = rate[k] * dt, tt = now; while (qh[k] < qa[k] && c > 0) { if (left[k] <= c) { tt += left[k] / rate[k]; c -= left[k]; if (tt < tdel[qh[k]]) tdel[qh[k]] = tt; qh[k]++; if (qh[k] < qa[k]) left[k] = bits[qh[k]]; } else { left[k] -= c; c = 0; } } }
        free(nq); }
    for (int v = 0; v < v0[K]; v++) rbar[v] = cnt[v] ? sum[v] / cnt[v] : -1; free(nA); free(nB); free(qh); free(qa); free(left); free(cnt); free(sum); free(rate); return 0; }
