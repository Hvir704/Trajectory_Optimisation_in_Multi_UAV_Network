/* REPLAY VERSION of planner.c (generated 26 Dec 2026 from the frozen file): the power law phi^(-P/R) is replaced by a penalty curve per station, set with run_tab. Build: gcc -O3 -march=native -ffast-math -shared -fPIC -o dyn/libplanner_r.so dyn/planner_r.c -lm */
/* Planner that reads the log of ONE run of dyn/network.c and proposes the next design (25 Dec 2026, exploratory). No simulation inside.
   Rates of any band map: recomputed on the logged snapshots (who hovers, who has queued data, where), with the backhaul activity of each station scaled by its own new rate (two passes).
   Age of any design, per territory k of station g (primes: candidate; x = old/new access rate, y = old/new energy share, phi = new/old backhaul rate, om = (Ph-Pf)/Pf):
     h' = h x;  c' = c y (1+om h')/(1+om h);  Jc' = Jc f/f', f = 1-h-c;  T'/T = (1+om h)/(y (1+om h'));
     R' = [RL T'/T + (R-RL) Jc'/Jc] phi^(-P/R), at most Wk T'/2 (everything carried home).     c is the commute less the tour legs it replaces, P the pathwise derivative, RL the part delivered by landing.
   Another fleet at station g: Jc' = Jc kap(K')/kap(K) fbar/fbar', hbar' = hbar K/K', cbar' = cbar K'/K, RL' = RL K/K'.
   Greedy descent on the predicted sum of ages, at most `moves` elementary moves: one slice of one station to another use; step du of energy from one station to another; one UAV more or less.
   Build: gcc -O3 -march=native -ffast-math -shared -fPIC -o libplanner.so planner.c -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define GM 8
#define NT 12 /* penalty of station g relative to the log when all its backhaul rates are multiplied by exp(-2 + 0.5 i), i = 0 .. NT - 1 */
#define SM 24
typedef struct { int g; float ub[GM], us[GM]; } VA; typedef struct { int g, z; float raw; int n; } VB;
#define VM 1024
typedef struct { int G, S, K, ns, nA, nB, nv[2][GM]; float *buf, *raw[2][GM], *nq[2][GM], *ub[2][GM][GM], *us[2][GM][GM]; VA *A; VB *B; double *IB, *IS; double ga, gb, ws, om, U, Pf, Ph, Bb, v; const int *st; const double *lg; const double *kap; const double *rm; const double *Wk; int KX; double act0[GM], x0[GM], r0[GM], served[GM]; int nb0[GM]; double tab[GM][NT]; } Log;
static void rates(const Log *L, const int *use, const double *sa, const double *sh, double *ia, double *rb) { /* mean upload time per bit and harmonic backhaul rate; sa, sh: scaling of the other stations' backhaul and upload activity */
    int G = L->G, S = L->S, na[GM] = {0}, nb[GM] = {0}, code[SM], uq[SM], cnt[SM], nu = 0; for (int s = 0; s < S; s++) { int c = 0; for (int g = 0; g < G; g++) { int u = use[g * S + s]; na[g] += u == 1; nb[g] += u == 2; c = c * 3 + u; } int i = 0; for (; i < nu; i++) if (code[i] == c) break; if (i == nu) { code[nu] = c; uq[nu] = s; cnt[nu++] = 1; } else cnt[i]++; }
    float I[VM], r[VM];
    for (int g = 0; g < G; g++) for (int t = 0; t < 2; t++) { int n = L->nv[t][g], nn = t ? nb[g] : na[g], me = t ? 2 : 1; if (!nn) { if (t) rb[g] = 0; else ia[g] = 1e9; continue; } if (!n) { if (t) rb[g] = 0; else ia[g] = 1 / (na[g] * L->ws * log2(1 + L->ga / (na[g] * L->ws))); continue; }
        const float *raw = L->raw[t][g]; float q0 = 1.0f / nn; for (int k = 0; k < n; k++) r[k] = 0;
        for (int p = 0; p < nu; p++) { int s = uq[p]; if (use[g * S + s] != me) continue; for (int k = 0; k < n; k++) I[k] = 1; for (int j = 0; j < G; j++) { int u = use[j * S + s]; if (!u || (j == g && t)) continue; if (u == 2 && j == g) continue; const float *z = u == 2 ? L->ub[t][g][j] : L->us[t][g][j]; float c = u == 2 ? sa[j] / nb[j] : sh[j] / na[j]; for (int k = 0; k < n; k++) I[k] += c * z[k]; }
            float c = cnt[p]; for (int k = 0; k < n; k++) r[k] += c * logf(1 + q0 * raw[k] / I[k]); }
        const float *nq = L->nq[t][g]; float su = 0; for (int k = 0; k < n; k++) su += nq[k] / r[k]; double m = su * M_LN2 / L->ws / n; if (t) rb[g] = 1 / m; else ia[g] = m; } }
static double curve(const double *t, double phi) { double x = (log(phi) + 2) / 0.5; if (x <= 0) return t[0]; if (x >= NT - 1) return t[NT - 1]; int i = (int)x; return exp(log(t[i]) + (x - i) * (log(t[i + 1]) - log(t[i]))); }
/* lg (K x 8): f, h, c, Jc, R, RL, P, T */
typedef struct { int ok; double ia[GM], rb[GM]; } RC;
static double age2(const Log *L, const int *use, const double *u, const double *u0, const int *Kg, const int *K0, double *Jg, RC *rc) {
    int G = L->G; double sa[GM], sh[GM], ia[GM], rb[GM], J = 0; for (int g = 0; g < G; g++) sa[g] = sh[g] = 1; int nb[GM] = {0}; for (int g = 0; g < G; g++) for (int s = 0; s < L->S; s++) nb[g] += use[g * L->S + s] == 2;
    if (rc && rc->ok) { memcpy(ia, rc->ia, sizeof ia); memcpy(rb, rc->rb, sizeof rb); }
    else { for (int it = 0; it < 2; it++) { rates(L, use, sa, sh, ia, rb); for (int g = 0; g < G; g++) { sh[g] = fmin(ia[g] / L->x0[g], 3); double a = L->act0[g]; sa[g] = nb[g] && rb[g] > 0 && L->r0[g] > 0 ? fmin(1, a * L->r0[g] / rb[g]) / fmax(a, .02) : 1; } } if (rc) { rc->ok = 1; memcpy(rc->ia, ia, sizeof ia); memcpy(rc->rb, rb, sizeof rb); } }
    for (int g = 0; g < G; g++) { double x = ia[g] / L->x0[g], y = u0[g] / u[g], Eb = L->U * u[g] / Kg[g], need = 2 * L->rm[g] * L->Pf / L->v + L->Ph * L->Bb * ia[g]; double E0 = L->U * u0[g] / K0[g], n0 = 2 * L->rm[g] * L->Pf / L->v + L->Ph * L->Bb * L->x0[g], sl = L->served[g] ? fmin(1, E0 / n0) : 1; /* reach: as tight as the run itself has shown to work */ if (ia[g] > 1 || Eb < (1 - 1e-9) * sl * need) { Jg[g] = 1e18; J += 1e18; continue; }
        double phi = L->r0[g] > 0 ? rb[g] / L->r0[g] : -1, Jc = 0, R = 0, RL = 0, PP = 0, W = 0, T = 0, Jc0 = 0, F0 = 0, hb = 0, cb = 0; int bad = 0;
        double tj = 0;
        for (int k = 0; k < L->K; k++) if (L->st[k] == g) { const double *q = L->lg + k * 8; double f = q[0], h = q[1], c = q[2], h1 = h * x, c1 = c * y * (1 + L->om * h1) / (1 + L->om * h), f1 = 1 - h1 - c1, w = L->Wk[k]; if (w <= 0) continue; if (f1 < .03) { bad = 1; break; }
            double jc = q[3] * f / f1, tr = (1 + L->om * h) / (y * (1 + L->om * h1)), T1 = q[7] * tr, cap = w * T1 / 2, r; if (nb[g] == 0) r = cap; else if (phi < 0) { r = cap; } else { double e = q[4] > 1e-9 ? fmin(q[6] / q[4], 4) : 0; (void)e; r = (q[5] * tr + fmax(q[4] - q[5], 0) * jc / q[3]) * curve(L->tab[g], phi); if (r > cap) r = cap; }
            tj += jc + r; Jc += jc; R += r; RL += fmin(q[5] * tr, r); Jc0 += q[3]; F0 += q[3] * f1; hb += w * h1; cb += w * c1; W += w; T += w * T1; }
        if (bad) { Jg[g] = 1e18; J += 1e18; continue; }
        if (Kg[g] != K0[g]) { double a = (double)K0[g] / Kg[g]; hb /= W; cb /= W; double f = 1 - hb - cb, f1 = 1 - hb * a - cb / a; if (f1 < .03 || !(L->kap[g * L->KX + Kg[g]] > 0)) { Jg[g] = 1e18; J += 1e18; continue; } double j1 = Jc * L->kap[g * L->KX + Kg[g]] / L->kap[g * L->KX + K0[g]] * f / f1; tj = j1 + RL * a + fmax(R - RL, 0) * j1 / Jc; }
        Jg[g] = tj; J += tj; }
    return J; }
static double age(const Log *L, const int *use, const double *u, const double *u0, const int *Kg, const int *K0, double *Jg) { return age2(L, use, u, u0, Kg, K0, Jg, 0); }
static Log *mk(int G, int S, int K, int ns, const int *st, const double *snap, const double *HX, const double *HY, const double *lg, const double *Wk, const double *kap, int KX, const double *rm, const double *par, const int *use) {
    Log *L = calloc(1, sizeof *L); L->G = G; L->S = S; L->K = K; L->ns = ns; L->ga = par[0]; L->gb = par[1]; L->ws = par[2] / S; double dh2 = par[3], hu2 = par[4], gx = par[5]; L->Pf = par[6]; L->Ph = par[7]; L->v = par[8]; L->Bb = par[9]; L->U = par[10]; L->om = (L->Ph - L->Pf) / L->Pf; L->st = st; L->lg = lg; L->Wk = Wk; L->kap = kap; L->KX = KX; L->rm = rm; for (int g = 0; g < G; g++) L->served[g] = par[11 + g];
    L->A = calloc(ns * K + 1, sizeof(VA)); L->B = calloc(ns * K + 1, sizeof(VB)); L->IB = calloc(ns * GM * GM, 8); L->IS = calloc(ns * GM * GM, 8); double nq[GM], tot[GM] = {0}, ac[GM] = {0};
    for (int z = 0; z < ns; z++) { const double *P = snap + z * K * 4; for (int g = 0; g < G; g++) nq[g] = 0; for (int k = 0; k < K; k++) { nq[st[k]] += P[k * 4 + 3]; tot[st[k]]++; ac[st[k]] += P[k * 4 + 3]; }
        for (int m = 0; m < K; m++) for (int i = 0; i < G; i++) if (i != st[m]) { double d2 = pow(P[m * 4] - HX[i], 2) + pow(P[m * 4 + 1] - HY[i], 2); if (P[m * 4 + 3]) L->IB[(z * GM + i) * GM + st[m]] += L->gb * (1e6 + dh2) / (d2 + dh2) / L->ws; if (P[m * 4 + 2]) L->IS[(z * GM + i) * GM + st[m]] += gx * L->ga * hu2 / (d2 + hu2) / L->ws; }
        for (int k = 0; k < K; k++) { int i = st[k]; const double *p = P + k * 4; if (p[2]) { VA *a = &L->A[L->nA++]; a->g = i; for (int m = 0; m < K; m++) if (m != k) { double d2 = pow(P[m * 4] - p[0], 2) + pow(P[m * 4 + 1] - p[1], 2); if (d2 < 1e4) d2 = 1e4; if (st[m] != i && P[m * 4 + 3]) a->ub[st[m]] += L->gb * 1e6 / d2 / L->ws; if (P[m * 4 + 2]) a->us[st[m]] += L->ga * hu2 / (d2 + hu2) / L->ws; } }
            if (p[3]) { VB *b = &L->B[L->nB++]; double d2 = pow(p[0] - HX[i], 2) + pow(p[1] - HY[i], 2); b->g = i; b->z = z; b->n = (int)nq[i]; b->raw = L->gb * (1e6 + dh2) / (d2 + dh2) / L->ws; } } }
    { int n = 0; for (int a = 0; a < L->nA; a++) L->nv[0][L->A[a].g]++; for (int b = 0; b < L->nB; b++) L->nv[1][L->B[b].g]++; for (int t = 0; t < 2; t++) for (int g = 0; g < G; g++) { if (L->nv[t][g] > VM) L->nv[t][g] = VM; n += L->nv[t][g] * (2 + 2 * G); }
      L->buf = malloc((n + 1) * sizeof(float)); float *z = L->buf; for (int t = 0; t < 2; t++) for (int g = 0; g < G; g++) { int m = L->nv[t][g]; L->raw[t][g] = z; z += m; L->nq[t][g] = z; z += m; for (int j = 0; j < G; j++) { L->ub[t][g][j] = z; z += m; L->us[t][g][j] = z; z += m; } }
      int c[2][GM] = {{0}}; for (int a = 0; a < L->nA; a++) { VA *q = &L->A[a]; int g = q->g, k = c[0][g]++; if (k >= VM) continue; L->raw[0][g][k] = L->ga / L->ws; L->nq[0][g][k] = 1; for (int j = 0; j < G; j++) { L->ub[0][g][j][k] = q->ub[j]; L->us[0][g][j][k] = q->us[j]; } }
      for (int b = 0; b < L->nB; b++) { VB *q = &L->B[b]; int g = q->g, k = c[1][g]++; if (k >= VM) continue; L->raw[1][g][k] = q->n * q->raw; L->nq[1][g][k] = q->n; for (int j = 0; j < G; j++) { L->ub[1][g][j][k] = L->IB[(q->z * GM + g) * GM + j]; L->us[1][g][j][k] = L->IS[(q->z * GM + g) * GM + j]; } } }
    for (int g = 0; g < G; g++) { L->act0[g] = tot[g] ? ac[g] / tot[g] : 0; L->x0[g] = 1; L->r0[g] = 0; } double o[GM]; for (int g = 0; g < G; g++) o[g] = 1; rates(L, use, o, o, L->x0, L->r0); return L; }
static void fr(Log *L) { free(L->buf); free(L->A); free(L->B); free(L->IB); free(L->IS); free(L); }
/* predicted ages of a given design from the log */
double predict(int G, int S, int K, int ns, const int *st, const double *snap, const double *HX, const double *HY, const double *lg, const double *Wk, const double *kap, int KX, const double *rm, const double *par, const int *use0, const double *u0, const int *K0, const int *use, const double *u, const int *Kg, double *Jg) {
    Log *L = mk(G, S, K, ns, st, snap, HX, HY, lg, Wk, kap, KX, rm, par, use0); double J = age(L, use, u, u0, Kg, K0, Jg); fr(L); return J; }
/* greedy descent; use, u, Kg are changed in place; ban: designs not to return (hash list). returns predicted J; info[0] moves made, info[1] evaluations */
static unsigned long hs(int G, int S, const int *use, const double *u, const int *Kg) { unsigned long h = 1469598103934665603UL; for (int i = 0; i < G * S; i++) h = (h ^ (use[i] + 1)) * 1099511628211UL; for (int g = 0; g < G; g++) { h = (h ^ (unsigned long)lround(u[g] * 1000)) * 1099511628211UL; h = (h ^ (Kg[g] + 7)) * 1099511628211UL; } return h; }
double plan(int G, int S, int K, int ns, const int *st, const double *snap, const double *HX, const double *HY, const double *lg, const double *Wk, const double *kap, int KX, const double *rm, const double *par, int *use, double *u, int *Kg, int moves, double du, const unsigned long *ban, int nban, double *info) {
    int use0[GM * SM], K0[GM]; double u0[GM], Jg[GM]; memcpy(use0, use, G * S * sizeof(int)); memcpy(K0, Kg, G * sizeof(int)); memcpy(u0, u, G * 8); Log *L = mk(G, S, K, ns, st, snap, HX, HY, lg, Wk, kap, KX, rm, par, use0); double J = age(L, use, u, u0, Kg, K0, Jg); long ne = 1; int mv = 0;
    for (; mv < moves; mv++) { double best = 1e30; int bt = -1, b1 = 0, b2 = 0, b3 = 0;
#define TRY(T, A, B_, C_) do { double q = age(L, use, u, u0, Kg, K0, Jg); ne++; if (q < best) { int bad = 0; if (nban) { unsigned long h = hs(G, S, use, u, Kg); for (int i = 0; i < nban; i++) if (ban[i] == h) { bad = 1; break; } } if (!bad) { best = q; bt = T; b1 = A; b2 = B_; b3 = C_; } } } while (0)
        for (int s = 0; s < S; s++) { int dup = 0; for (int r = 0; r < s && !dup; r++) { int eq = 1; for (int g = 0; g < G; g++) eq &= use[g * S + s] == use[g * S + r]; dup = eq; } if (dup) continue; for (int g = 0; g < G; g++) { int o = use[g * S + s]; for (int c = 0; c < 3; c++) if (c != o) { use[g * S + s] = c; TRY(0, g, s, c); } use[g * S + s] = o; } }
        for (int a = 0; a < G; a++) for (int b = 0; b < G; b++) if (a != b && u[a] > 2 * du) { double ua = u[a], ub = u[b]; u[a] -= du; u[b] += du; TRY(1, a, b, 0); u[a] = ua; u[b] = ub; }
        for (int g = 0; g < G; g++) for (int d = -1; d <= 1; d += 2) { int o = Kg[g], n = o + d; if (n < 1 || n >= KX || abs(n - K0[g]) > 1) continue; Kg[g] = n; TRY(2, g, d, 0); Kg[g] = o; }
        if (bt < 0 || (best >= J * (1 - 1e-5) && !(nban && mv == 0))) break; J = best; if (bt == 0) use[b1 * S + b2] = b3; else if (bt == 1) { u[b1] -= du; u[b2] += du; } else Kg[b1] += b2; }
    info[0] = mv; info[1] = ne; fr(L); return J; }
unsigned long hashd(int G, int S, const int *use, const double *u, const int *Kg) { return hs(G, S, use, u, Kg); }

/* ---- many logs (second version). Every finished run i keeps its log and design. The age of station g at a candidate d is interpolated in ln between the predictions of all logs, weights (1/(D_ig + 0.05))^2.5, where D_ig counts only what
   matters to station g: its own slices, energy steps, fleet, and (at 1/4) the changes of other stations on slices that g uses. Exact at every design already run, station by station, so good settings of different stations can be
   combined and a failed run corrects the next plan. The plan minimises sum_g exp(m_g - kap s_g), s_g = sg sqrt(min_i D_ig): an allowance for what is not known yet. */
typedef struct { Log *L; int use[GM * SM], K[GM]; double u[GM], J[GM]; double *own; int *st; } Run;
void *run_new(int G, int S, int K, int ns, const int *st, const double *snap, const double *HX, const double *HY, const double *lg, const double *Wk, const double *kap, int KX, const double *rm, const double *par, const int *use, const double *u, const int *Kg, const double *J) {
    Run *r = calloc(1, sizeof *r); int nk = G * KX; r->own = malloc((9 * K + nk + G) * 8); r->st = malloc(K * sizeof(int)); memcpy(r->st, st, K * sizeof(int)); double *a = r->own, *b = a + 8 * K, *c = b + K, *d = c + nk; memcpy(a, lg, 8 * K * 8); memcpy(b, Wk, K * 8); memcpy(c, kap, nk * 8); memcpy(d, rm, G * 8);
    r->L = mk(G, S, K, ns, r->st, snap, HX, HY, a, b, c, KX, d, par, use); memcpy(r->use, use, G * S * sizeof(int)); memcpy(r->u, u, G * 8); memcpy(r->K, Kg, G * sizeof(int)); memcpy(r->J, J, G * 8); return r; }
void run_tab(void *p, const double *t) { Run *r = p; memcpy(r->L->tab, t, sizeof r->L->tab); }
void run_free(void *p) { Run *r = p; fr(r->L); free(r->own); free(r->st); free(r); }
static double multi(int G, int S, Run **R, int n, int near, const int *use, const double *u, const int *Kg, double du, double kap, double sg, double *Jg, RC *rc) {
    double D[64][GM]; for (int i = 0; i < n; i++) { for (int g = 0; g < G; g++) { double d = fabs(u[g] - R[i]->u[g]) / du + 3 * abs(Kg[g] - R[i]->K[g]); for (int s = 0; s < S; s++) { int a = use[g * S + s], b = R[i]->use[g * S + s]; d += a != b; if (a || b) for (int j = 0; j < G; j++) if (j != g) d += .25 * (use[j * S + s] != R[i]->use[j * S + s]); } D[i][g] = d; } }
    double num[GM] = {0}, den[GM] = {0}, mn[GM]; for (int g = 0; g < G; g++) mn[g] = 1e30; char pick[64] = {0};
    for (int g = 0; g < G; g++) { char used[64] = {0}; for (int q = 0; q < near && q < n; q++) { int b = -1; for (int i = 0; i < n; i++) if (!used[i] && (b < 0 || D[i][g] < D[b][g])) b = i; used[b] = 1; pick[b] |= 1; if (D[b][g] < mn[g]) mn[g] = D[b][g]; } }
    int inf[GM] = {0}; for (int i = 0; i < n; i++) if (pick[i]) { double q[GM]; age2(R[i]->L, use, u, R[i]->u, Kg, R[i]->K, q, rc ? rc + i : 0); for (int g = 0; g < G; g++) { if (q[g] > 1e17) { if (D[i][g] <= mn[g] + 1e-9) inf[g] = 1; continue; } double w = pow(1 / (D[i][g] + .05), 2.5); num[g] += w * log(q[g]); den[g] += w; } }
    double J = 0; for (int g = 0; g < G; g++) { if (inf[g] || den[g] <= 0) { Jg[g] = 1e18; J += 1e18; continue; } Jg[g] = exp(num[g] / den[g]); J += Jg[g] * exp(-kap * sg * sqrt(mn[g])); }
    return J; }
double predict2(int G, int S, void **R, int n, int near, const int *use, const double *u, const int *Kg, double du, double *Jg) { return multi(G, S, (Run **)R, n, near, use, u, Kg, du, 0, 0, Jg, 0); }
static double greedy(int G, int S, Run **R, int n, int near, int *use, double *u, int *Kg, const int *Kmax, int moves, double du, double kap, double sg, int *mvo, long *neo) {
    double Jg[GM], J = multi(G, S, R, n, near, use, u, Kg, du, kap, sg, Jg, 0); long ne = 1; int mv = 0; RC rc[64];
    for (; mv < moves; mv++) { double best = 1e30; int b[5] = {-1, 0, 0, 0, 0}; for (int i = 0; i < n; i++) rc[i].ok = 0;
#define TR(T, A, B_, C_, D_, RR_) do { double q = multi(G, S, R, n, near, use, u, Kg, du, kap, sg, Jg, RR_); ne++; if (q < best) { best = q; b[0] = T; b[1] = A; b[2] = B_; b[3] = C_; b[4] = D_; } } while (0)
        for (int s = 0; s < S; s++) { int dup = 0; for (int r = 0; r < s && !dup; r++) { int eq = 1; for (int g = 0; g < G; g++) { eq &= use[g * S + s] == use[g * S + r]; for (int i = 0; i < n && eq; i++) eq &= R[i]->use[g * S + s] == R[i]->use[g * S + r]; } dup = eq; } if (dup) continue; for (int g = 0; g < G; g++) { int o = use[g * S + s]; for (int c = 0; c < 3; c++) if (c != o) { use[g * S + s] = c; TR(0, g, s, c, 0, 0); } use[g * S + s] = o; } }
        for (int f = 0; f < G; f++) for (int t = 0; t < G; t++) if (f != t) for (int m = 1; m <= 4; m *= 2) { if (u[f] < (m + 1.5) * du) continue; double uf = u[f], ut = u[t]; u[f] -= m * du; u[t] += m * du; TR(1, f, t, m, 0, rc);
                    for (int w = 0; w < 2; w++) for (int d = -1; d <= 1; d += 2) { int g = w ? t : f, k = Kg[g] + d; if (k < 1 || k > Kmax[g]) continue; Kg[g] = k; TR(3, f, t, m, w ? d * 2 : d, rc); Kg[g] = k - d; } u[f] = uf; u[t] = ut; }
        for (int g = 0; g < G; g++) for (int d = -1; d <= 1; d += 2) { int o = Kg[g], k = o + d; if (k < 1 || k > Kmax[g]) continue; Kg[g] = k; TR(2, g, d, 0, 0, rc); Kg[g] = o; }
        if (b[0] < 0 || best >= J * (1 - 1e-5)) break; J = best; if (b[0] == 0) use[b[1] * S + b[2]] = b[3]; else if (b[0] == 2) Kg[b[1]] += b[2]; else { u[b[1]] -= b[3] * du; u[b[2]] += b[3] * du; if (b[0] == 3) { if (abs(b[4]) == 2) Kg[b[2]] += b[4] / 2; else Kg[b[1]] += b[4]; } } }
    *mvo = mv; *neo += ne; return J; }
/* plan from the given design and from `rst` shaken copies of it (shake random changes each); the best predicted plan is returned */
double plan2(int G, int S, void **RR, int n, int near, int *use, double *u, int *Kg, const int *Kmax, int moves, double du, double kap, double sg, int rst, int shake, unsigned long seed, double *info) {
    Run **R = (Run **)RR; int U0[GM * SM], K0[GM], BU[GM * SM], BK[GM], mv, bm = 0; double u0[GM], Bu[GM], JB = 1e30; long ne = 0; memcpy(U0, use, G * S * sizeof(int)); memcpy(K0, Kg, G * sizeof(int)); memcpy(u0, u, G * 8); unsigned long z = seed * 2654435761UL + 88172645463325252UL;
#define RN(m) (z ^= z << 13, z ^= z >> 7, z ^= z << 17, (int)((z >> 11) % (unsigned long)(m)))
    for (int r = 0; r <= rst; r++) { memcpy(use, U0, G * S * sizeof(int)); memcpy(Kg, K0, G * sizeof(int)); memcpy(u, u0, G * 8);
        if (r) for (int q = 0; q < shake; q++) { int t = RN(10); if (t < 7) { int g = RN(G), s = RN(S); use[g * S + s] = RN(3); } else if (t < 9) { int a = RN(G), b = RN(G), m = 1 + RN(4); if (a != b && u[a] > (m + 1.5) * du) { u[a] -= m * du; u[b] += m * du; } } else { int g = RN(G), k = Kg[g] + (RN(2) ? 1 : -1); if (k >= 1 && k <= Kmax[g]) Kg[g] = k; } }
        int bad = 0; for (int g = 0; g < G; g++) { int c = 0; for (int s = 0; s < S; s++) c += use[g * S + s] == 1; bad |= !c; } if (bad) continue; double J = greedy(G, S, R, n, near, use, u, Kg, Kmax, moves, du, kap, sg, &mv, &ne); if (J < JB) { JB = J; bm = mv; memcpy(BU, use, G * S * sizeof(int)); memcpy(BK, Kg, G * sizeof(int)); memcpy(Bu, u, G * 8); } }
    memcpy(use, BU, G * S * sizeof(int)); memcpy(Kg, BK, G * sizeof(int)); memcpy(u, Bu, G * 8); info[0] = bm; info[1] = ne; return JB; }
