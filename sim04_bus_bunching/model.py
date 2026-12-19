"""Bus bunching: an event-driven loop-route model, vectorised over runs.

Every parameter below was fixed before the first run and is NOT tuned to a hoped-for result. All are ASSUMED (no
source in the repo).

Route: a circular loop of ``n_stops`` equally spaced stops. ``buses`` buses start evenly spaced IN POSITION
(N/B stops apart) and all run the same direction. The timetable (used only by the hold policies) is a loop time
``route_buses * headway_s`` = 6 * 8 min = 48 min, i.e. a scheduled headway of 8 min. The free-running loop time is
``(1 - slack) * 48`` min = 43.2 min: 10 % recovery time that the hold policies can use (without any slack nothing
can be held). Travel time per segment is derived so that a bus running at the planned load takes exactly that:

    tau_f   = free loop time / N                           (time per stop, travel + dwell)
    dwell_0 = door + (board + alight) * lambda * h_f       (h_f = free loop time / route_buses = 7.2 min)
    travel  = tau_f - dwell_0                              (mean; lognormal noise with CV ``cv``, mean preserved)

Passengers: Poisson arrivals at each stop (rate ``lam_per_min``), FIFO. A bus that reaches a stop:
  * waits behind the bus ahead if that one has not yet left (``sep_s`` after its departure; NO OVERTAKING: a bus
    cannot serve a stop before its leader has served it; enforced by an explicit readiness rule);
  * alights ``floor(load * alight_p + u)`` passengers (memoryless: mean ride 1/alight_p = 10 stops; u is a fixed
    uniform draw, stochastic rounding);
  * boards the passengers waiting at that instant, up to capacity; dwell = door + board * boarders + alight *
    alighters, and 0 if nobody boards or alights (the bus does not stop);
  * at a timepoint (every ``tp_every``-th stop) the policy may hold it longer (capped at ``hold_cap_s``);
  * passengers who arrive while the bus is still at the stop (dwell or hold) board it too, at no extra dwell time
    (simplification: boarding time is charged only to those waiting at the bus's arrival).
Policies at timepoints: ``none`` (leave when done), ``schedule_hold`` (not before the timetable time),
``headway_hold`` (not before the bus ahead's departure from that stop + ``hold_f`` * scheduled headway).
``extra_bus`` is ``none`` with ``buses = route_buses + 1`` (same route, same travel times).

Time is continuous. Every event is "bus b serves stop s": all runs advance in lock step, one event per run per
iteration (the ready bus with the earliest service start in each run).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

POLICIES = ("none", "schedule_hold", "headway_hold")
BM = 8            # draws exist for up to 8 buses (extra bus and fleet sensitivity use the same draws)
KM = 320          # arrivals drawn per stop (unit exponentials)
V = 220           # visits per bus drawn
PRE = 900.0       # arrivals are generated from -PRE seconds
OFF = 1.0e5       # row offset for the flat searchsorted trick (seconds)
SNAP_S = 60.0


@dataclass(frozen=True)
class Params:
    n_stops: int = 20
    buses: int = 6
    route_buses: int = 6               # fleet the timetable is built for
    headway_s: float = 480.0           # scheduled headway H = 8 min -> timetable loop = route_buses * H = 48 min
    slack: float = 0.10                # free-run loop time = (1 - slack) * timetable loop
    headway_ref_s: float | None = None  # yardstick H for the metrics; None = scheduled headway of this fleet
    lam_per_min: float = 0.5           # passenger arrivals per stop per minute
    door_s: float = 5.0
    board_s: float = 2.5
    alight_s: float = 1.0
    alight_p: float = 0.1
    cap: int = 80
    crowd: int = 60                    # "crowded" = departs with at least this load (75 % of capacity)
    cv: float = 0.12                   # coefficient of variation of the travel time per segment
    sep_s: float = 3.0
    tp_every: int = 5
    hold_f: float = 0.95               # headway_hold target = hold_f * scheduled headway of the fleet
    hold_cap_s: float = 900.0
    warm_s: float = 1800.0
    meas_s: float = 10800.0
    drain_s: float = 1800.0
    bunch_frac: float = 0.25
    travel_s: float | None = None      # override of the derived mean travel time (tests)
    load0: int | None = None           # override of the initial load (tests)

    def with_(self, **kw) -> "Params":
        return dataclasses.replace(self, **kw)

    # ---- derived (single place, so everything stays consistent) ----
    @property
    def sched_loop_s(self) -> float:
        return self.route_buses * self.headway_s

    @property
    def sched_h_s(self) -> float:          # scheduled headway of this fleet
        return self.sched_loop_s / self.buses

    @property
    def h_ref_s(self) -> float:
        return self.headway_ref_s if self.headway_ref_s is not None else self.sched_h_s

    @property
    def free_loop_s(self) -> float:
        return (1.0 - self.slack) * self.sched_loop_s

    @property
    def tau_f(self) -> float:
        return self.free_loop_s / self.n_stops

    @property
    def tau_s(self) -> float:
        return self.sched_loop_s / self.n_stops

    @property
    def h_free_s(self) -> float:
        return self.free_loop_s / self.route_buses

    @property
    def dwell0_s(self) -> float:
        return self.door_s + (self.board_s + self.alight_s) * self.lam_per_min / 60.0 * self.h_free_s

    @property
    def travel_mean_s(self) -> float:
        return self.travel_s if self.travel_s is not None else self.tau_f - self.dwell0_s

    @property
    def sigma(self) -> float:
        return math.sqrt(math.log(1.0 + self.cv ** 2))

    @property
    def t_meas_end(self) -> float:
        return self.warm_s + self.meas_s

    @property
    def t_sim(self) -> float:
        return self.t_meas_end + self.drain_s

    @property
    def initial_load(self) -> int:
        if self.load0 is not None:
            return self.load0
        return int(round(self.lam_per_min / 60.0 * self.h_free_s / self.alight_p))

    @property
    def hold_target_s(self) -> float:
        return self.hold_f * self.sched_h_s


def draw(seed: int, i: int, p: Params):
    """Run i's random draws, independent of policy and of every parameter except the stop count:
    E [N, KM] unit exponentials (arrival gaps), Z [BM, V] standard normals (travel noise, per bus and visit),
    U [BM, V] uniforms (alighting rounding)."""
    rng = np.random.default_rng([seed, i])
    E = rng.standard_exponential((p.n_stops, KM))
    Z = rng.standard_normal((BM, V))
    U = rng.random((BM, V))
    return E, Z, U


def draws(seed: int, p: Params, runs: int, start: int = 0):
    D = [draw(seed, i, p) for i in range(start, start + runs)]
    return [np.stack(x) for x in zip(*D)]


def arrival_times(p: Params, E: np.ndarray) -> np.ndarray:
    """[R, N, K] sorted arrival times (s), starting from -PRE."""
    return -PRE + np.cumsum(E, axis=-1) / max(p.lam_per_min / 60.0, 1e-9)   # zero demand: first arrival ~ 1e9 s away


def initial_state(p: Params):
    """Even start in position. Returns n0 [B] (next unwrapped stop), A0 [B] (arrival time there), t_last [N] (time
    of the last service of each stop before t = 0)."""
    N, B = p.n_stops, p.buses
    x = N - np.arange(B) * N / B                         # unwrapped position of bus b at t = 0 (bus 0 at stop 0)
    n0 = np.ceil(x - 1e-9).astype(np.int64)
    A0 = (n0 - x) * p.tau_f
    t_last = np.full(N, -np.inf)
    for b in range(B):
        for s in range(N):
            m = n0[b] - 1 - ((n0[b] - 1 - s) % N)
            t_last[s] = max(t_last[s], A0[b] - (n0[b] - m) * p.tau_f)
    return n0, A0, t_last


class Arrivals:
    """Flat-sorted arrival times for counting with one searchsorted call (row = run * N + stop)."""

    def __init__(self, arr: np.ndarray):
        R, N, K = arr.shape
        self.R, self.N, self.K = R, N, K
        rows = R * N
        off = (np.arange(rows, dtype=np.float64) * OFF).reshape(R, N, 1)
        self.keys = (np.minimum(arr, OFF * 0.9) + off).ravel()
        self.S = np.zeros((rows, K + 1))
        self.S[:, 1:] = np.cumsum(arr.reshape(rows, K), axis=1)
        self.S = self.S.ravel()
        self.arr = arr.reshape(rows, K)

    def count(self, row, t, side="right"):
        return np.searchsorted(self.keys, row * OFF + t, side=side) - row * self.K

    def prefix(self, row, idx):
        return self.S[row * (self.K + 1) + idx]


def simulate(p: Params, policy: str, E, Z, U, a0_shift=None, keep_log: bool = False) -> dict:
    """Run all R runs of one case. E [R,N,KM], Z [R,BM,V], U [R,BM,V]. Returns per-run arrays (and logs)."""
    if policy not in POLICIES:
        raise ValueError(policy)
    R, N, B = E.shape[0], p.n_stops, p.buses
    if B > BM:
        raise ValueError("buses > BM")
    W, TM, TS = p.warm_s, p.t_meas_end, p.t_sim
    H = p.h_ref_s
    arr = arrival_times(p, E)
    if arr[..., -1].min() <= TS + 1.0:
        raise RuntimeError("too few arrivals drawn for this rate/horizon")
    A = Arrivals(arr)
    rr = np.arange(R)
    rows_all = rr[:, None] * N + np.arange(N)[None, :]                  # [R, N]
    n0, A0, t_last = initial_state(p)
    if a0_shift is not None:
        A0 = A0 + np.asarray(a0_shift, float)
    sig_mult = np.exp(p.sigma * Z[:, :B, :] - 0.5 * p.sigma ** 2)       # lognormal, mean 1
    travel = p.travel_mean_s * sig_mult                                  # [R, B, V]
    Uu = U[:, :B, :]

    nxt = np.tile(n0, (R, 1))
    Anext = np.tile(A0, (R, 1)).astype(np.float64)
    load = np.full((R, B), p.initial_load, dtype=np.int64)
    visit = np.zeros((R, B), dtype=np.int64)
    prev_start = np.zeros((R, B)); prev_load = load.astype(np.float64).copy()
    last_dep = np.tile(t_last, (R, 1)); last_start = last_dep.copy()
    head = A.count(rows_all, np.broadcast_to(t_last, (R, N)), "left")    # passengers waiting at t = 0 start here
    head0 = head.copy()
    I0 = A.count(rows_all, W, "left"); I1 = A.count(rows_all, TM, "right")
    ls1 = np.full((R, N), -1e9); lb1 = np.zeros((R, N)); ll1 = np.zeros((R, N))
    ls2 = np.full((R, N), -1e9); lb2 = np.zeros((R, N)); ll2 = np.zeros((R, N))

    z = lambda: np.zeros(R)
    acc = {k: z() for k in (
        "meas_board", "meas_wsum", "meas_gtH", "meas_gt2H", "h_n", "h_sum", "h_sq", "g_sq", "g_sum", "stay_sum",
        "visits", "bunched_visits", "crowded_visits", "load_sum", "boarders", "board_load", "board_crowded",
        "pass_s", "cap_events", "left_behind", "alighters", "boarded_all", "holds", "hold_sum", "hold_max",
        "viol", "tp_events", "board_gt_plan", "visits_gt_plan", "long_tot", "long_f2", "long_f3", "all_tot", "all_f2", "all_f3", "max_load")}
    nb = int(math.ceil(TS / 1800.0))
    bin_n = np.zeros((R, nb)); bin_w = np.zeros((R, nb))
    logt = np.full((R, B, V), 1e7); logd = np.full((R, B, V), 1e7); logn = np.zeros((R, B, V), np.int64)
    logm = np.zeros((R, B, V), np.int32); loglo = np.zeros((R, B, V), np.int16)
    sig_a0 = A0; sig_n0 = n0

    while True:
        stop_all = nxt % N
        ld = last_dep[rr[:, None], stop_all]
        cs = np.maximum(Anext, ld + p.sep_s)
        lead_n = np.roll(nxt, 1, axis=1).copy(); lead_n[:, 0] += N
        cs = np.where((lead_n > nxt) & (Anext <= TS), cs, np.inf)
        b = cs.argmin(1)
        tmin = cs[rr, b]
        act = np.nonzero(np.isfinite(tmin))[0]
        if act.size == 0:
            break
        r = act; bb = b[act]; start = tmin[act]
        n = nxt[r, bb]; s = n % N; row = r * N + s
        k = visit[r, bb]
        if k.max() >= V:
            raise RuntimeError("visit draws exhausted")
        # --- alight and board at the arrival of the service
        L = load[r, bb]
        alight = np.minimum(L, np.floor(L * p.alight_p + Uu[r, bb, k]).astype(np.int64))
        La = L - alight
        room = p.cap - La
        hq = head[r, s]
        c0 = A.count(row, start)
        board1 = np.minimum(c0 - hq, room)
        dwell = np.where(board1 + alight > 0, p.door_s + p.board_s * board1 + p.alight_s * alight, 0.0)
        t_dw = start + dwell
        # --- hold
        ldep = last_dep[r, s]
        tp = (s % p.tp_every) == 0
        dep = t_dw.copy(); target = t_dw.copy()
        if policy == "schedule_hold":
            target = np.maximum(t_dw, sig_a0[bb] + (n - sig_n0[bb]) * p.tau_s)
        elif policy == "headway_hold":
            target = np.maximum(t_dw, ldep + p.hold_target_s)
        capped = np.minimum(target, t_dw + p.hold_cap_s)
        dep = np.where(tp, capped, t_dw)
        hold = dep - t_dw
        viol = tp & (dep < target - 1e-6) & (target - t_dw < p.hold_cap_s - 1e-6)   # left before target without the cap
        # --- late boarders (arrive while the bus is at the stop), capacity
        c1 = A.count(row, dep)
        m = np.minimum(c1 - hq, room)
        left = c1 - hq - m
        Ld = La + m
        # --- waits of boarded (FIFO indices [hq, hq+m)); arrivals after `start` board with zero wait
        wcnt = np.maximum(0, np.minimum(hq + m, c0) - hq)
        cH = A.count(row, start - H, "left"); c2H = A.count(row, start - 2 * H, "left")
        i0 = I0[r, s]; i1 = I1[r, s]
        lo = np.maximum(hq, i0); hi = np.minimum(hq + wcnt, i1)
        cntw = np.maximum(0, hi - lo)
        hi_s = np.maximum(hi, lo)
        wsum_meas = np.where(cntw > 0, cntw * start - (A.prefix(row, hi_s) - A.prefix(row, lo)), 0.0)
        meas_cnt = np.maximum(0, np.minimum(hq + m, i1) - np.maximum(hq, i0))
        acc["meas_board"][r] += meas_cnt
        acc["meas_wsum"][r] += wsum_meas
        acc["meas_gtH"][r] += np.maximum(0, np.minimum(hi, cH) - lo)
        acc["meas_gt2H"][r] += np.maximum(0, np.minimum(hi, c2H) - lo)
        wsum_all = np.where(wcnt > 0, wcnt * start - (A.prefix(row, hq + wcnt) - A.prefix(row, hq)), 0.0)
        bi = np.minimum((start // 1800).astype(np.int64), nb - 1)
        bin_n[r, bi] += m; bin_w[r, bi] += wsum_all
        acc["boarded_all"][r] += m; acc["alighters"][r] += alight
        # --- window statistics (events whose service start is inside the measurement window)
        inw = (start >= W) & (start <= TM)
        iw = inw.astype(np.float64)
        h = start - last_start[r, s]
        acc["h_n"][r] += iw; acc["h_sum"][r] += iw * h; acc["h_sq"][r] += iw * h * h
        # exact renewal bookkeeping for arrivals inside [W, TM]: waiting area of the gap [ldep, start] and time covered
        glo = np.maximum(ldep, W); ghi = np.minimum(start, TM)
        ok = ghi > glo
        acc["g_sq"][r] += np.where(ok, ((start - glo) ** 2 - (start - ghi) ** 2) / 2.0, 0.0)
        acc["g_sum"][r] += np.where(ok, ghi - glo, 0.0)
        acc["stay_sum"][r] += np.maximum(0.0, np.minimum(dep, TM) - np.maximum(start, W))
        acc["visits"][r] += iw
        acc["bunched_visits"][r] += iw * (h < p.bunch_frac * H)
        crowded = Ld >= p.crowd
        acc["crowded_visits"][r] += iw * crowded
        acc["load_sum"][r] += iw * Ld
        acc["board_gt_plan"][r] += iw * m * (Ld > p.initial_load)
        acc["visits_gt_plan"][r] += iw * (Ld > p.initial_load)
        acc["boarders"][r] += iw * m
        acc["board_load"][r] += iw * m * Ld
        acc["board_crowded"][r] += iw * m * crowded
        acc["cap_events"][r] += iw * (left > 0)
        acc["left_behind"][r] += iw * left
        acc["tp_events"][r] += iw * tp
        acc["holds"][r] += iw * (hold > 1e-9)
        acc["hold_sum"][r] += iw * hold
        acc["hold_max"][r] = np.maximum(acc["hold_max"][r], hold)
        acc["viol"][r] += viol
        acc["max_load"][r] = np.maximum(acc["max_load"][r], Ld)
        pl = prev_load[r, bb]; ps_ = prev_start[r, bb]
        acc["pass_s"][r] += pl * np.maximum(0.0, np.minimum(start, TM) - np.maximum(ps_, W))
        # --- "threes": long-wait boarders (> H) followed within 2 min by another bus
        lH = np.maximum(0, np.minimum(hq + wcnt, cH) - hq).astype(np.float64)
        d1 = start - ls1[r, s]; d12 = ls1[r, s] - ls2[r, s]
        f2 = d1 <= 120.0
        f3 = f2 & (d12 <= 120.0)
        acc["long_f2"][r] += f2 * ll1[r, s]; acc["all_f2"][r] += f2 * lb1[r, s]
        acc["long_f3"][r] += f3 * ll2[r, s]; acc["all_f3"][r] += f3 * lb2[r, s]
        acc["long_tot"][r] += iw * lH; acc["all_tot"][r] += iw * m
        ls2[r, s] = ls1[r, s]; lb2[r, s] = lb1[r, s]; ll2[r, s] = ll1[r, s]
        ls1[r, s] = start; lb1[r, s] = iw * m; ll1[r, s] = iw * lH
        # --- commit
        head[r, s] = hq + m
        last_dep[r, s] = dep
        last_start[r, s] = start
        load[r, bb] = Ld
        prev_start[r, bb] = start; prev_load[r, bb] = Ld
        nxt[r, bb] = n + 1
        visit[r, bb] = k + 1
        Anext[r, bb] = dep + travel[r, bb, k]
        logt[r, bb, k] = start; logd[r, bb, k] = dep; logn[r, bb, k] = n
        logm[r, bb, k] = m; loglo[r, bb, k] = Ld

    for bidx in range(B):   # close the last segment of every bus at the end of the window
        acc["pass_s"] += prev_load[:, bidx] * np.maximum(0.0, TM - np.maximum(prev_start[:, bidx], W))

    out = dict(acc)
    out["arrived_total"] = A.count(rows_all, TS).sum(1) - head0.sum(1)            # arrivals after the start state
    out["queue_end"] = (A.count(rows_all, TS) - head).sum(1)
    out["onboard_end"] = load.sum(1)
    out["onboard_start"] = np.full(R, B * p.initial_load, dtype=np.int64)
    out["unboarded_meas"] = np.maximum(0, I1 - np.maximum(head, I0)).sum(1)
    out["meas_arrived"] = np.maximum(0, I1 - I0).sum(1)
    out["bin_n"] = bin_n; out["bin_w"] = bin_w
    out["visit_count"] = visit
    out.update(snapshots(p, logt, logn, n0, A0))
    if keep_log:
        out["logt"] = logt; out["logd"] = logd; out["logn"] = logn; out["logm"] = logm; out["loglo"] = loglo
        out["head"] = head; out["head0"] = head0
    return out


def snapshots(p: Params, logt, logn, n0, A0) -> dict:
    """Bus positions every SNAP_S seconds from 0 to the end of the measurement window, from the service log
    (linear between service starts); bunch = two consecutive buses closer than bunch_frac * (N / B) stops."""
    R, B, Vv = logt.shape
    N = p.n_stops
    # virtual entry 0: one stop before the first service, one free stop-time earlier
    t = np.concatenate([np.broadcast_to((A0 - p.tau_f)[None, :, None], (R, B, 1)), logt], axis=2)
    n = np.concatenate([np.broadcast_to((n0 - 1)[None, :, None], (R, B, 1)).astype(np.float64), logn.astype(np.float64)], axis=2)
    # fill the unlogged tail with the last real value
    nreal = (logt < 1e6).sum(2)
    idxs = np.arange(Vv + 1)[None, None, :]
    last_n = np.take_along_axis(n, nreal[:, :, None], axis=2)
    n = np.where(idxs > nreal[:, :, None], last_n, n)
    snaps = np.arange(0.0, p.t_meas_end + 1e-9, SNAP_S)
    S = snaps.size
    OFF2 = 2.0e7
    rowid = (np.arange(R)[:, None] * B + np.arange(B)[None, :])
    keys = (t + rowid[:, :, None] * OFF2).ravel()
    q = rowid[:, :, None] * OFF2 + snaps[None, None, :]
    idx = np.searchsorted(keys, q.ravel(), side="right").reshape(R, B, S) - 1 - (rowid[:, :, None] * (Vv + 1))
    idx = np.clip(idx, 0, Vv)
    i1 = np.minimum(idx + 1, Vv)
    tf = t.reshape(R * B, Vv + 1); nf = n.reshape(R * B, Vv + 1)
    rid = np.broadcast_to(rowid[:, :, None], idx.shape)
    t0 = tf[rid, idx]; t1 = tf[rid, i1]; n0_ = nf[rid, idx]; n1_ = nf[rid, i1]
    frac = np.clip((snaps[None, None, :] - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    pos = (n0_ + frac * (n1_ - n0_)) % N                                           # [R, B, S]
    ps = np.sort(pos, axis=1)
    gaps = np.diff(ps, axis=1, append=ps[:, :1, :] + N)                            # [R, B, S], gap after sorted bus i
    thr = p.bunch_frac * N / B
    small = gaps < thr
    inb = small | np.roll(small, 1, axis=1)
    anyb = small.any(1)                                                            # [R, S]
    win = (snaps >= p.warm_s) & (snaps <= p.t_meas_end)
    first = np.where(anyb.any(1), snaps[np.argmax(anyb, axis=1)], np.nan)
    nbins = int(math.ceil(p.t_meas_end / 1800.0))
    bi = np.minimum((snaps // 1800).astype(int), nbins - 1)
    bunch_bin = np.stack([anyb[:, bi == j].mean(1) for j in range(nbins)], axis=1)
    return {"bunch_time_share": anyb[:, win].mean(1), "bunch_bus_share": inb[:, :, win].mean((1, 2)),
            "t_first_bunch_s": first, "bunch_bin": bunch_bin,
            "max_gap_ratio": (gaps[:, :, win].max(1) / (N / B)).mean(1),
            "any_bunch_ever": anyb.any(1)}
