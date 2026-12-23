/* C version of cyclic_sched.Ctx.uav_J with cut_sortie inlined: same IEEE double operations in the same order.
   gcc -O2 -fno-fast-math -ffp-contract=off -fno-builtin-pow -shared -fPIC -o fast_uavj.so fast_uavj.c -lm
   Python's float ** 2 calls libm pow, so pow is called here too (not folded to x*x). Returns -1 if the clock does not advance. */
#include <math.h>
#include <string.h>
#define DD(a,b) D[(size_t)(a)*(M+1)+(b)]
double uavj(const int *seq, int n, const int *mem, int nm, int k, int K, int M, const double *D, const double *dh, const double *w,
            double lam, double R, double B, double Ph, double v, double Pf_v, double Eu, double burn, double H, double t_c)
{
    double tlast[M], integ[M], hov[M], alone[M]; char in[M]; int route[n + 1];
    for (int q = 0; q < M; q++) { tlast[q] = 0.0; integ[q] = 0.0; hov[q] = 0.0; alone[q] = 0.0; in[q] = 0; }
    double t = (double)k * t_c / (double)K, Ts = 0.0; int hasTs = 0, ptr = 0;
    while (t < H) {
        int nr = 0;
        if (n) {
            double a0 = hasTs ? Ts : t_c, Tsx = t_c > a0 ? t_c : a0;
            for (int q = 0; q < nm; q++) {
                int i = mem[q]; double x = (t - tlast[i] + 0.5 * Tsx) * lam; if (B < x) x = B;
                double de = x / R; hov[i] = Ph * de; alone[i] = 2.0 * Pf_v * dh[i] + hov[i];
            }
            int cur = M, stop = -1, last = -1; double E = Eu;
            for (int s = 0; s < n; s++) {
                int pos = (ptr + s) % n, j = seq[pos];
                if (alone[j] > Eu) continue;
                if (in[j]) { stop = pos; break; }
                double e_leg = Pf_v * DD(cur, j) + hov[j];
                if (e_leg + Pf_v * dh[j] <= E + 1e-6) { route[nr++] = j; in[j] = 1; E -= e_leg; cur = j; last = pos; }
                else { stop = pos; break; }
            }
            if (stop < 0) stop = nr ? (last + 1) % n : ptr;
            ptr = stop; for (int q = 0; q < nr; q++) in[route[q]] = 0;
        }
        double t0 = t, E = Eu; int cur = M, nvis = 0;
        for (int q = 0; q < nr; q++) {
            int j = route[q]; double d = DD(cur, j);
            if (Pf_v * (d + dh[j]) > E) break;
            double ta = t + d / v, x = (ta - tlast[j]) * lam; if (B < x) x = B;
            double dw = x / R, e_step = Pf_v * d + Ph * dw;
            if (e_step + Pf_v * dh[j] > E) { t = ta; cur = j; break; }
            double a = burn > tlast[j] ? burn : tlast[j], b = H < ta ? H : ta;
            if (b > a) integ[j] += 0.5 * (pow(b - tlast[j], 2.0) - pow(a - tlast[j], 2.0));
            tlast[j] = ta; t = ta + dw; E -= e_step; cur = j; nvis += 1;
        }
        t += DD(cur, M) / v;
        double dur = t - t0; Ts = hasTs ? 0.9 * Ts + 0.1 * dur : dur; hasTs = 1;
        if (nvis == 0) t += t_c;
        if (!(t > t0)) return -1.0;
    }
    double J = 0.0;
    for (int q = 0; q < nm; q++) {
        int i = mem[q]; double a = burn > tlast[i] ? burn : tlast[i];
        if (H > a) integ[i] += 0.5 * (pow(H - tlast[i], 2.0) - pow(a - tlast[i], 2.0));
        J += w[i] * integ[i];
    }
    return J;
}
