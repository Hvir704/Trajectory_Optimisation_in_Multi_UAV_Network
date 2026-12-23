/* C version of the time loop of channel_params.relay_fade: same IEEE operations in the same order, deliveries in the same order.
   gcc -O2 -fno-fast-math -ffp-contract=off -shared -fPIC -o fast_relay.so fast_relay.c
   Rates: rt[k*(K+1)+n] points to the array for UAV k with n active UAVs, or NULL. When a NULL is needed the function returns 1 with (*mk,*mn) set, before
   the step changes any queue; the caller fills it and calls again (state is kept in st). Returns 0 at the end. */
#include <stddef.h>
typedef struct { long it, vi, no; double busy; int phase; } St;
int relay_loop(St *s, long nt, const double *grid, double dt, int K, long nv, const int *vk, const int *vj, const double *vta, const double *vtu, double *bits,
               const long *lo, const double *land, long *li, const unsigned char *air, const double **rt, long *head, long *tail, long *item, int *mk, int *mn,
               int *oj, double *od, double *og)
{   /* queue of UAV k: item[k*nv + head[k] .. tail[k]) holds visit indices */
    int act[K];
    for (; s->it < nt - 1; s->it++, s->phase = 0) {
        double t = grid[s->it];
        if (!s->phase) {
            while (s->vi < nv && vtu[s->vi] <= t) { int k = vk[s->vi]; item[(long)k * nv + tail[k]++] = s->vi; s->vi++; }
            for (int k = 0; k < K; k++)
                while (li[k] < lo[k + 1] - lo[k] && land[lo[k] + li[k]] <= t) {
                    double tl = land[lo[k] + li[k]];
                    for (long q = head[k]; q < tail[k]; q++) { long c = item[(long)k * nv + q]; oj[s->no] = vj[c]; od[s->no] = tl; og[s->no++] = vta[c]; }
                    head[k] = tail[k]; li[k]++;
                }
            s->phase = 1;
        }
        int n = 0;
        for (int k = 0; k < K; k++) if (tail[k] > head[k] && air[(long)k * nt + s->it]) act[n++] = k;
        if (!n) continue;
        for (int a = 0; a < n; a++) if (!rt[act[a] * (K + 1) + n]) { *mk = act[a]; *mn = n; return 1; }
        s->busy += dt;
        for (int a = 0; a < n; a++) {
            int k = act[a]; double r = rt[k * (K + 1) + n][s->it], cap = r * dt, tc = t;
            while (tail[k] > head[k] && cap > 0) {
                long c = item[(long)k * nv + head[k]];
                if (bits[c] <= cap) { tc += bits[c] / r; cap -= bits[c]; oj[s->no] = vj[c]; od[s->no] = tc; og[s->no++] = vta[c]; head[k]++; }
                else { bits[c] -= cap; cap = 0.0; }
            }
        }
    }
    return 0;
}
