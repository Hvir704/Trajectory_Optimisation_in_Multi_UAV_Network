# SIM2: second, independent implementation of the delivery layer (spec)

Purpose: all GS-side ages in the TWC paper come from one implementation of the delivery layer (twc/delivery.py,
"simulator 1"). SIM2 re-implements that layer from the paper's model text (Sec. System Model, "One band, two links"
and "Age at the ground station") with a different numerical method, so that the paper's numbers and conclusions can
be checked against two implementations.

Scope. The collection process (UAV mobility, visits, uploads, sortie lengths, landings) comes from the companion
paper's simulator (dyn_env.py) and is validated there. SIM2 takes its trace as input and recomputes everything that
the TWC paper adds: the backhaul queueing, carry, delivery times and the collection and GS-side ages.

Independence. SIM2 is written from this spec and the paper text. Its author has not consulted the relay, carry or
collect functions of twc/delivery.py while writing it (the module docstring, which states the model and the channel
parameters, and age_J were seen). The author of SIM2 is the same assistant that wrote simulator 1, so this is an
independent implementation, not an independent author; a reviewer-grade check by a different author can start from
this file alone. Any disagreement between the simulators is reported as found; SIM2 is not tuned to agree.

## Inputs (one trace file per collection run; format in Section 5)
- M sensors, weights w_i, home/GS position x_0 (UAVs at height h = 100 m, GS mast h_gs = 10 m, dh = h - h_gs).
- Scoring window [T_b, T_e] (T_b = burn-in end, T_e = horizon end), all times in seconds from mission start.
- K UAV slots k = 0..K-1. A slot is always airborne: a landing UAV is replaced at once by a charged one that launches
  from the depot, so slot k's time line is a sequence of sorties separated by its landing times.
- Waypoints of slot k: (t, x, y), nondecreasing t; the position between consecutive waypoints is linear in time
  (constant within a hover).
- Visits: (slot, sensor, t_v, t_ue, bits): arrival time t_v (the sample is fresh as of t_v), upload end t_ue >= t_v,
  bits uploaded. Visits whose upload never ended are absent (or have t_ue missing) and are ignored entirely.
- Landings: (slot, t_land).
- Backhaul configurations: (W_b [Hz], snr_1km_db, env), env in {fs, urban, suburban, dense}.

## 1. Collection age (mode "collect")
Visit (i, t_v) is delivered at t_v.

## 2. Carry (mode "carry")
A visit made by slot k during a sortie is delivered at that sortie's landing, i.e. at the first landing time of slot
k that is >= t_ue. Visits after the last landing of a slot are never delivered.

## 3. Relay (mode "relay")
- Backhaul SNR at horizontal distance d from x_0:
  S(d) = s1 * (10^6 + dh^2)/(d^2 + dh^2) * 10^(-(ex(d) - ex(1000))/10), s1 = 10^(snr_1km_db/10),
  ex(d) = P(d) eta_L + (1 - P(d)) eta_N, P(d) = 1/(1 + a exp(-b (theta(d) - a))), theta(d) = atan2(dh, d) in degrees,
  (a, b, eta_L, eta_N): urban (9.61, 0.16, 1.0, 20.0), suburban (4.88, 0.43, 0.1, 21.0), dense (12.08, 0.11, 1.6,
  23.0); fs: ex = 0.
- A visit's chunk (its bits) enters slot k's FIFO queue at t_ue. A slot transmits while its queue holds a chunk.
- At time t let n(t) be the number of slots with a non-empty queue. Each of them sends at
  r_k(t) = (W_b / n) log2(1 + n S(d_k(t))), d_k(t) = |position of slot k at t - x_0|.
- FIFO: the head chunk is sent first; a chunk is delivered when its last bit has been sent. A chunk of 0 bits is
  delivered as soon as it reaches the head of the queue (immediately if the queue is empty).
- At slot k's landing every chunk still queued is delivered at t_land and the queue empties; the replacement starts
  empty.
- Chunks queued after a slot's last landing are delivered when sent, if before T_e, else never.

## 4. Age (all modes)
For sensor i, g_i(t) = max{ t_v : visit of i delivered by t }, with g_i = 0 before the first delivery (the mission
starts fresh). J = sum_i w_i (1/(T_e - T_b)) int_{T_b}^{T_e} (t - g_i(t)) dt. Deliveries after T_e do not count.
Report J for collect, carry and every relay configuration, plus for relay the fraction of [T_b, T_e] during which
n(t) >= 1 (busy fraction).

## Numerical method (deliberately different from simulator 1's fixed time step)
Event-driven, exact up to quadrature: events are chunk arrivals (t_ue), landings, waypoint times and head-chunk
completions. Between events n and every transmitting slot's trajectory segment are fixed; the bits a slot sends over
[t0, t1] are int r_k dt computed by adaptive Gauss-Kronrod or Simpson quadrature to relative tolerance 1e-9, and the
completion time of the head chunk is found by bracketing and bisection on that integral. Unit checks: constant
position and a single slot reproduce bits / r exactly; a saturated slot with constant arrival rate reproduces the
fluid delay T/2 (1 - 1/rho) in its limit.

## 5. Trace file format (text, whitespace separated; written by export_trace.py)
    HEADER M K T_b T_e x0 y0 h h_gs
    W w_0 ... w_{M-1}
    WP k t x y            (one line per waypoint)
    VISIT k i t_v t_ue bits
    LAND k t
    CFG W_b snr_1km_db env
SIM2 output: one line per mode/config: MODE collect J; MODE carry J; RELAY W_b snr_1km_db env J busy_frac.

## Interpretations the paper text leaves open (each fixed here before any comparison)
I1 A chunk is delivered when its last bit is sent (not bit by bit).
I2 Zero-bit chunks: delivered on reaching the head of the queue.
I3 Visits without an upload end are ignored.
I4 g_i = 0 at mission start.
I5 Queue state at slot replacement: emptied at landing (everything queued is delivered at landing).
I6 n counts slots with a non-empty queue, including slots whose only queued chunk is being sent; slots on the
   ground do not exist (replacement is instantaneous).
I7 The access and backhaul links are independent (full duplex): a hovering UAV can transmit on the backhaul.
