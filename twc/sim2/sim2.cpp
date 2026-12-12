// SIM2: independent implementation of the TWC delivery layer (see SIM2_SPEC.md).
// Reads one trace file (Section 5 of the spec) and prints collect, carry and relay ages.
// Event-driven: between events the number n of transmitting slots is fixed; bits sent by a slot are the integral of
// r_k(t) = (W_b/n) log2(1 + n S(d_k(t))) along its piecewise-linear path (adaptive Simpson), and the completion time
// of a head chunk is found by bisection on that integral.
// Build: g++ -O2 -std=c++17 -o sim2 sim2.cpp     Run: ./sim2 file.trace
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct WP { double t, x, y; };
struct Visit { int k, i; double tv, tue, bits; };
struct Cfg { double Wb, snr_db; std::string env; };
struct Deliv { int i; double td, tv; };

struct Trace {
    int M = 0, K = 0; double Tb = 0, Te = 0, x0 = 0, y0 = 0, h = 100, hgs = 10;
    std::vector<double> w;
    std::map<int, std::vector<WP>> wp;
    std::vector<Visit> visits;
    std::map<int, std::vector<double>> land;
    std::vector<Cfg> cfgs;
};

static Trace read_trace(const char* path) {
    Trace T; std::ifstream f(path); std::string line;
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    while (std::getline(f, line)) {
        std::istringstream s(line); std::string tag; s >> tag;
        if (tag == "HEADER") s >> T.M >> T.K >> T.Tb >> T.Te >> T.x0 >> T.y0 >> T.h >> T.hgs;
        else if (tag == "W") { double v; while (s >> v) T.w.push_back(v); }
        else if (tag == "WP") { int k; WP p; s >> k >> p.t >> p.x >> p.y; T.wp[k].push_back(p); }
        else if (tag == "VISIT") {
            Visit v; std::string tue; s >> v.k >> v.i >> v.tv >> tue >> v.bits;
            if (tue == "nan") continue;                                 // I3: no upload end -> ignored
            v.tue = std::stod(tue); T.visits.push_back(v);
        } else if (tag == "LAND") { int k; double t; s >> k >> t; T.land[k].push_back(t); }
        else if (tag == "CFG") { Cfg c; s >> c.Wb >> c.snr_db >> c.env; T.cfgs.push_back(c); }
    }
    for (auto& kv : T.wp) std::stable_sort(kv.second.begin(), kv.second.end(), [](const WP& a, const WP& b) { return a.t < b.t; });
    for (auto& kv : T.land) std::sort(kv.second.begin(), kv.second.end());
    if ((int)T.w.size() != T.M) { std::fprintf(stderr, "weights %zu != M %d\n", T.w.size(), T.M); std::exit(1); }
    return T;
}

// ---------- channel ----------
struct Channel {
    double s1, dh; bool fs; double a, b, eL, eN, ex1;
    Channel(double snr_db, const std::string& env, double h, double hgs) {
        s1 = std::pow(10.0, snr_db / 10.0); dh = h - hgs; fs = (env == "fs");
        if (env == "urban") { a = 9.61; b = 0.16; eL = 1.0; eN = 20.0; }
        else if (env == "suburban") { a = 4.88; b = 0.43; eL = 0.1; eN = 21.0; }
        else if (env == "dense") { a = 12.08; b = 0.11; eL = 1.6; eN = 23.0; }
        else if (env == "fs") { a = b = eL = eN = 0; }
        else { std::fprintf(stderr, "unknown env %s\n", env.c_str()); std::exit(1); }
        ex1 = fs ? 0.0 : ex(1000.0);
    }
    double ex(double d) const {
        double th = std::atan2(dh, std::max(d, 1e-9)) * 180.0 / M_PI;
        double P = 1.0 / (1.0 + a * std::exp(-b * (th - a)));
        return P * eL + (1 - P) * eN;
    }
    double S(double d) const {
        double s = s1 * (1e6 + dh * dh) / (d * d + dh * dh);
        if (!fs) s *= std::pow(10.0, -(ex(d) - ex1) / 10.0);
        return s;
    }
};

// ---------- trajectories ----------
struct Path {
    std::vector<WP> p;
    // segment index containing t: last waypoint with t_j <= t
    size_t seg(double t) const {
        auto it = std::upper_bound(p.begin(), p.end(), t, [](double v, const WP& q) { return v < q.t; });
        return it == p.begin() ? 0 : (size_t)(it - p.begin()) - 1;
    }
    void pos(double t, double& x, double& y) const {
        if (p.empty()) { x = y = 0; return; }
        size_t j = seg(t);
        if (j + 1 >= p.size() || t <= p[j].t) { x = p[j].x; y = p[j].y; if (t < p[0].t) { x = p[0].x; y = p[0].y; } return; }
        double u = (t - p[j].t) / (p[j + 1].t - p[j].t);
        if (p[j + 1].t <= p[j].t) u = 1.0;
        x = p[j].x + u * (p[j + 1].x - p[j].x); y = p[j].y + u * (p[j + 1].y - p[j].y);
    }
    // next waypoint time strictly after t (or +inf)
    double next_bp(double t) const {
        auto it = std::upper_bound(p.begin(), p.end(), t, [](double v, const WP& q) { return v < q.t; });
        return it == p.end() ? std::numeric_limits<double>::infinity() : it->t;
    }
};

struct Rate {
    const Path* P; const Channel* C; double x0, y0, Wb; int n;
    double r(double t) const {
        double x, y; P->pos(t, x, y);
        double d = std::hypot(x - x0, y - y0);
        return Wb / n * std::log2(1.0 + n * C->S(d));
    }
};

static double simpson_rec(const Rate& R, double a, double b, double fa, double fm, double fb, double whole, double tol, int depth) {
    double m = 0.5 * (a + b), lm = 0.5 * (a + m), rm = 0.5 * (m + b);
    double flm = R.r(lm), frm = R.r(rm);
    double left = (m - a) / 6 * (fa + 4 * flm + fm), right = (b - m) / 6 * (fm + 4 * frm + fb);
    double d = left + right - whole;
    if (depth <= 0 || std::fabs(d) <= 15 * tol) return left + right + d / 15;
    return simpson_rec(R, a, m, fa, flm, fm, left, tol / 2, depth - 1) + simpson_rec(R, m, b, fm, frm, fb, right, tol / 2, depth - 1);
}

// integral of r over [a,b] where [a,b] lies within one path segment (smooth integrand)
static double integ_smooth(const Rate& R, double a, double b) {
    if (b <= a) return 0.0;
    double fa = R.r(a), fb = R.r(b), fm = R.r(0.5 * (a + b));
    double whole = (b - a) / 6 * (fa + 4 * fm + fb);
    double tol = 1e-10 * std::max(std::fabs(whole), 1e-300);
    return simpson_rec(R, a, b, fa, fm, fb, whole, tol, 40);
}

// integral of r over [a,b], split at the path's waypoint times
static double integ(const Rate& R, double a, double b) {
    double s = 0, t = a;
    while (t < b) {
        double nb = std::min(R.P->next_bp(t), b);
        s += integ_smooth(R, t, nb); t = nb;
    }
    return s;
}

// earliest tau in (a, b] with integ(a, tau) >= B; returns +inf if not reached by b
static double completion(const Rate& R, double a, double b, double B) {
    if (B <= 0) return a;
    double t = a, acc = 0;
    while (t < b) {
        double nb = std::min(R.P->next_bp(t), b);
        double piece = integ_smooth(R, t, nb);
        if (acc + piece >= B) {
            double lo = t, hi = nb, need = B - acc;
            for (int it = 0; it < 200 && hi - lo > 1e-9 * std::max(1.0, hi); ++it) {
                double mid = 0.5 * (lo + hi);
                if (integ_smooth(R, t, mid) >= need) hi = mid; else lo = mid;
            }
            return hi;
        }
        acc += piece; t = nb;
    }
    return std::numeric_limits<double>::infinity();
}

// ---------- age ----------
static double ageJ(const Trace& T, std::vector<Deliv>& D) {
    std::vector<std::vector<std::pair<double, double>>> per(T.M);
    for (auto& d : D) if (d.td <= T.Te) per[d.i].push_back({d.td, d.tv});
    double tot = 0;
    for (int i = 0; i < T.M; ++i) {
        auto& ev = per[i]; std::sort(ev.begin(), ev.end());
        double g = 0, t = 0, acc = 0;                                    // I4: g = 0 at start
        auto add = [&](double a, double b) {                              // int_a^b (s - g) ds clipped to [Tb, Te]
            a = std::max(a, T.Tb); b = std::min(b, T.Te);
            if (b > a) acc += (b * b - a * a) / 2 - g * (b - a);
        };
        for (auto& e : ev) { add(t, e.first); t = std::max(t, e.first); g = std::max(g, e.second); }
        add(t, T.Te);
        tot += T.w[i] * acc;
    }
    return tot / (T.Te - T.Tb);
}

// ---------- modes ----------
static std::vector<Deliv> collect(const Trace& T) {
    std::vector<Deliv> D; for (auto& v : T.visits) D.push_back({v.i, v.tv, v.tv}); return D;
}

static double first_land_at_or_after(const Trace& T, int k, double t) {
    auto it = T.land.find(k);
    if (it == T.land.end()) return std::numeric_limits<double>::infinity();
    auto jt = std::lower_bound(it->second.begin(), it->second.end(), t);
    return jt == it->second.end() ? std::numeric_limits<double>::infinity() : *jt;
}

static std::vector<Deliv> carry(const Trace& T) {
    std::vector<Deliv> D;
    for (auto& v : T.visits) { double tl = first_land_at_or_after(T, v.k, v.tue); if (std::isfinite(tl)) D.push_back({v.i, tl, v.tv}); }
    return D;
}

struct Chunk { int i; double tv, rem; };

static std::vector<Deliv> relay(const Trace& T, const Cfg& c, double& busy) {
    const double INF = std::numeric_limits<double>::infinity();
    Channel ch(c.snr_db, c.env, T.h, T.hgs);
    std::map<int, Path> paths; for (auto& kv : T.wp) paths[kv.first].p = kv.second;
    std::vector<int> slots; for (auto& kv : paths) slots.push_back(kv.first);
    for (auto& v : T.visits) if (!paths.count(v.k)) { paths[v.k]; slots.push_back(v.k); }
    std::sort(slots.begin(), slots.end()); slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    std::map<int, std::deque<Chunk>> Q; std::map<int, size_t> landi;
    std::vector<Visit> arr = T.visits;
    std::stable_sort(arr.begin(), arr.end(), [](const Visit& a, const Visit& b) { return a.tue < b.tue; });
    std::vector<Deliv> D; size_t ai = 0; double t = 0; busy = 0;
    auto next_land = [&](int k) -> double {
        auto it = T.land.find(k); if (it == T.land.end()) return INF;
        size_t j = landi[k]; return j < it->second.size() ? it->second[j] : INF;
    };
    auto flush_zero_heads = [&](int k, double now) {                      // I2
        auto& q = Q[k]; while (!q.empty() && q.front().rem <= 0) { D.push_back({q.front().i, now, q.front().tv}); q.pop_front(); }
    };
    while (t < T.Te) {
        std::vector<int> tx; for (int k : slots) if (!Q[k].empty()) tx.push_back(k);
        int n = (int)tx.size();
        double t_arr = ai < arr.size() ? arr[ai].tue : INF, t_land = INF;
        for (int k : slots) t_land = std::min(t_land, next_land(k));
        double t_ex = std::min({t_arr, t_land, T.Te});
        double t_c = INF; int kc = -1;
        for (int k : tx) {
            Rate R{&paths[k], &ch, T.x0, T.y0, c.Wb, n};
            double tau = completion(R, t, t_ex, Q[k].front().rem);
            if (tau < t_c) { t_c = tau; kc = k; }
        }
        double tn = std::min(t_ex, t_c);
        if (n > 0) busy += std::max(0.0, std::min(tn, T.Te) - std::max(t, T.Tb));
        for (int k : tx) {                                                // advance every transmitting head
            if (k == kc && tn == t_c) continue;
            Rate R{&paths[k], &ch, T.x0, T.y0, c.Wb, n};
            Q[k].front().rem -= integ(R, t, tn);
            if (Q[k].front().rem < 0) Q[k].front().rem = 0;               // numerical guard
        }
        t = tn;
        if (t >= T.Te && t_c > T.Te) break;
        if (kc >= 0 && tn == t_c) {                                       // head completion (I1)
            D.push_back({Q[kc].front().i, t, Q[kc].front().tv}); Q[kc].pop_front(); flush_zero_heads(kc, t);
        }
        while (ai < arr.size() && arr[ai].tue <= t) {                     // arrivals before landings at equal times
            const Visit& v = arr[ai++];
            Q[v.k].push_back({v.i, v.tv, v.bits}); flush_zero_heads(v.k, t);
        }
        for (int k : slots) while (next_land(k) <= t) {                   // I5: deliver everything queued at landing
            double tl = next_land(k);
            for (auto& q : Q[k]) D.push_back({q.i, tl, q.tv});
            Q[k].clear(); landi[k]++;
        }
    }
    busy /= (T.Te - T.Tb);
    return D;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: sim2 file.trace\n"); return 1; }
    Trace T = read_trace(argv[1]);
    auto Dc = collect(T); std::printf("MODE collect %.17g\n", ageJ(T, Dc));
    auto Dk = carry(T);   std::printf("MODE carry %.17g\n", ageJ(T, Dk));
    bool dump = argc > 2 && std::string(argv[2]) == "--dump";
    for (auto& c : T.cfgs) {
        double busy; auto Dr = relay(T, c, busy);
        if (dump) for (auto& d : Dr) std::printf("DELIV %d %.17g %.17g\n", d.i, d.td, d.tv);
        std::printf("RELAY %.17g %.17g %s %.17g %.17g\n", c.Wb, c.snr_db, c.env.c_str(), ageJ(T, Dr), busy);
    }
    return 0;
}
