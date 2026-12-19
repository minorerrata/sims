import numpy as np
import pytest

from sim04_bus_bunching.model import (
    BM, KM, POLICIES, V, Params, arrival_times, draw, draws, initial_state, simulate,
)
from sim04_bus_bunching.run import case_params, paired

SEED = 7


def sim(p, policy="none", runs=4, seed=SEED, **kw):
    E, Z, U = draws(seed, p, runs)
    return simulate(p, policy, E, Z, U, keep_log=True, **kw), (E, Z, U)


def events(o, r):
    """All services of run r as (start, dep, bus, unwrapped stop, boarders), time-ordered; padded entries removed."""
    ev = []
    B = o["logt"].shape[1]
    for b in range(B):
        for k in range(o["logt"].shape[2]):
            if o["logt"][r, b, k] < 1e6:
                ev.append((o["logt"][r, b, k], o["logd"][r, b, k], b, o["logn"][r, b, k], o["logm"][r, b, k]))
    return sorted(ev)


def det_inputs(p, runs=1):
    """Deterministic arrivals (one every 1/rate seconds), no travel noise needed, alighting rounding fixed."""
    E = np.ones((runs, p.n_stops, KM)); Z = np.zeros((runs, BM, V)); U = np.full((runs, BM, V), 0.5)
    return E, Z, U


def test_derived_parameters_are_consistent():
    p = Params()
    assert p.sched_loop_s == 2880 and p.headway_s == 480
    assert abs(p.tau_f * p.n_stops - 0.9 * 2880) < 1e-9
    assert abs(p.travel_mean_s + p.dwell0_s - p.tau_f) < 1e-9
    assert p.initial_load == 36 and p.sched_h_s == 480 and p.hold_target_s == 456


def test_initial_state_is_evenly_spaced_and_leaders_are_ahead():
    p = Params()
    n0, A0, t_last = initial_state(p)
    pos = n0 - A0 / p.tau_f
    gaps = -np.diff(pos)                                  # bus b - bus b+1 positions
    assert np.allclose(gaps, p.n_stops / p.buses)
    assert np.allclose(pos[0] - pos[-1] - p.n_stops, -p.n_stops / p.buses)   # ring closes: last to first also 10/3
    assert (t_last < 0).all() and (t_last > -p.sched_h_s - 1).all()
    lead = np.roll(n0, 1).copy(); lead[0] += p.n_stops
    assert (lead > n0).all()


def test_determinism_per_seed_and_difference_across_seeds():
    p = Params(); a, _ = sim(p, runs=3); b, _ = sim(p, runs=3); c, _ = sim(p, runs=3, seed=SEED + 1)
    assert np.array_equal(a["meas_wsum"], b["meas_wsum"]) and np.array_equal(a["logt"], b["logt"])
    assert not np.array_equal(a["meas_wsum"], c["meas_wsum"])


@pytest.mark.parametrize("policy", POLICIES)
def test_batch_equals_single_run(policy):
    p = Params()
    batch, _ = sim(p, policy, runs=4)
    for i in range(4):
        E, Z, U = draws(SEED, p, 1, start=i)
        one = simulate(p, policy, E, Z, U)
        for k in ("meas_wsum", "meas_board", "h_sq", "visits", "load_sum", "board_load", "pass_s", "hold_sum"):
            assert one[k][0] == pytest.approx(batch[k][i], rel=1e-12, abs=1e-9), (policy, i, k)
        assert np.array_equal(one["bunch_bin"][0], batch["bunch_bin"][i])


@pytest.mark.parametrize("policy", POLICIES)
def test_conservation_every_passenger_boards_once_or_is_counted_waiting(policy):
    p = Params(); o, (E, _, _) = sim(p, policy, runs=4)
    assert (o["queue_end"] >= 0).all()
    assert np.array_equal(o["arrived_total"], o["boarded_all"] + o["queue_end"])
    assert np.array_equal(o["onboard_end"], o["onboard_start"] + o["boarded_all"] - o["alighters"])
    # brute force replay: boarders at each stop are the next m in the FIFO line, never beyond what has arrived
    arr = arrival_times(p, E)
    for r in range(4):
        taken = o["head0"][r].copy()
        for start, dep, b, n, m in events(o, r):
            s = n % p.n_stops
            assert taken[s] + m <= np.searchsorted(arr[r, s], dep, side="right")
            taken[s] += m
        assert np.array_equal(taken, o["head"][r])
        assert o["boarded_all"][r] == taken.sum() - o["head0"][r].sum()


def test_recomputed_waits_match_the_reported_sum():
    p = Params(); o, (E, _, _) = sim(p, "none", runs=3)
    arr = arrival_times(p, E)
    for r in range(3):
        taken = o["head0"][r].copy(); tot = 0.0; n = 0
        for start, dep, b, nn, m in events(o, r):
            s = nn % p.n_stops
            for i in range(taken[s], taken[s] + m):
                a = arr[r, s, i]
                if p.warm_s <= a <= p.t_meas_end:
                    tot += max(0.0, start - a); n += 1
            taken[s] += m
        assert n == o["meas_board"][r] and tot == pytest.approx(o["meas_wsum"][r], rel=1e-9)


@pytest.mark.parametrize("policy", POLICIES)
def test_no_overtaking_and_no_two_buses_in_a_stop(policy):
    p = Params(); o, _ = sim(p, policy, runs=4)
    for r in range(4):
        by_stop = {}
        for start, dep, b, n, m in events(o, r):
            by_stop.setdefault(n % p.n_stops, []).append((start, dep, b))
        for s, seq in by_stop.items():
            for (s0, d0, b0), (s1, d1, b1) in zip(seq, seq[1:]):
                assert (b1 - b0) % p.buses == 1                 # order at every stop is the fixed cyclic order
                assert s1 >= d0 + p.sep_s - 1e-9                # the bus ahead has left (plus the separation)
        for b in range(p.buses):                                 # time and stop advance monotonically per bus
            t = o["logt"][r, b]; t = t[t < 1e6]; n = o["logn"][r, b][: t.size]
            assert (np.diff(t) > 0).all() and (np.diff(n) == 1).all()
            assert (o["logd"][r, b][: t.size] >= t).all()


def test_capacity_never_exceeded_and_binds_when_small():
    p = Params(); o, _ = sim(p, "none", runs=6)
    assert o["loglo"].max() <= p.cap
    q = p.with_(cap=12); o2, _ = sim(q, "none", runs=3)
    assert o2["loglo"].max() <= 12 and (o2["cap_events"] > 0).all() and (o2["left_behind"] > 0).all()
    assert (o2["queue_end"] > o["queue_end"][:3]).all()


def test_zero_noise_zero_demand_stays_perfectly_evenly_spaced_forever():
    p = Params(lam_per_min=0.0, cv=0.0, load0=0).with_(travel_s=Params().tau_f)
    for policy in ("none",):
        o, _ = sim(p, policy, runs=1)
        by_stop = {}
        for start, dep, b, n, m in events(o, 0):
            by_stop.setdefault(n % p.n_stops, []).append(start)
        want = p.n_stops / p.buses * p.tau_f
        for s, ts in by_stop.items():
            assert len(ts) > 30
        gaps = np.concatenate([np.diff(ts) for ts in by_stop.values()])
        # consecutive buses at one stop are 10/3 stops apart in position except across the ring seam: the seam gap
        # is the same 10/3 stops, so every gap equals the even gap
        assert gaps == pytest.approx(want, abs=1e-6)
        assert o["bunch_time_share"][0] == 0 and not o["any_bunch_ever"][0]
        assert o["boarded_all"][0] == 0 and o["hold_max"][0] == 0


def test_hand_built_delayed_bus_gap_ahead_grows_gap_behind_shrinks():
    p = Params(cv=0.0)
    E, Z, U = det_inputs(p)
    o = simulate(p, "none", E, Z, U, a0_shift=[0, 0, 60.0, 0, 0, 0], keep_log=True)
    ev = events(o, 0)
    def at(bus, stop_mod):
        return {n: s for s, d, b, n, m in ev if b == bus and n % p.n_stops == stop_mod}
    ahead, behind = [], []
    for s in range(p.n_stops):
        t1, t2, t3 = at(1, s), at(2, s), at(3, s)
        common = sorted(set(t1) & set(t2) & set(t3))
        if len(common) >= 3:
            ahead.append([t2[n] - t1[n] for n in (common[0], common[-1])])
            behind.append([t3[n] - t2[n] for n in (common[0], common[-1])])
    ahead, behind = np.array(ahead), np.array(behind)
    assert len(ahead) >= 10
    assert (ahead[:, 1] > ahead[:, 0]).mean() > 0.9           # the delayed bus falls further behind its leader
    assert (behind[:, 1] < behind[:, 0]).mean() > 0.9         # and the bus behind it catches up
    assert ahead[:, 1].mean() - ahead[:, 0].mean() > 30 and behind[:, 0].mean() - behind[:, 1].mean() > 30


def test_even_spacing_with_demand_but_no_disturbance_does_not_bunch_but_a_small_delay_does_and_hold_prevents_it():
    p = Params(cv=0.0)
    E, Z, U = det_inputs(p)
    base = simulate(p, "none", E, Z, U)
    kick = simulate(p, "none", E, Z, U, a0_shift=[0, 0, 40.0, 0, 0, 0])
    kick_hold = simulate(p, "headway_hold", E, Z, U, a0_shift=[0, 0, 40.0, 0, 0, 0])
    assert base["bunch_time_share"][0] < kick["bunch_time_share"][0]
    assert kick["bunch_time_share"][0] > 0.3
    assert kick_hold["bunch_time_share"][0] == 0.0 and not kick_hold["any_bunch_ever"][0]


@pytest.mark.parametrize("policy", ("schedule_hold", "headway_hold"))
def test_holding_never_leaves_before_target_and_never_holds_forever(policy):
    p = Params(); o, _ = sim(p, policy, runs=4)
    assert (o["viol"] == 0).all() and (o["hold_max"] > 0).all() and (o["hold_max"] <= p.hold_cap_s).all()
    n0, A0, _ = initial_state(p)
    for r in range(4):
        last_dep = {}
        for start, dep, b, n, m in sorted(events(o, r), key=lambda e: e[0]):
            s = n % p.n_stops
            if s % p.tp_every == 0:
                if policy == "schedule_hold":
                    assert dep >= A0[b] + (n - n0[b]) * p.tau_s - 1e-6 or dep - start >= p.hold_cap_s
                else:
                    if s in last_dep:
                        assert dep >= last_dep[s] + p.hold_target_s - 1e-6 or dep - start >= p.hold_cap_s
            last_dep[s] = dep


def test_hold_cap_binds_exactly_and_none_never_holds():
    q = Params(hold_f=100.0, hold_cap_s=30.0); o, _ = sim(q, "headway_hold", runs=2)
    assert np.allclose(o["hold_max"], 30.0, atol=1e-6) and (o["viol"] == 0).all()
    tiny = Params(hold_cap_s=0.0); o0, _ = sim(tiny, "schedule_hold", runs=2)
    assert (o0["hold_max"] == 0.0).all()
    p = Params(); o1, _ = sim(p, "none", runs=2)
    assert (o1["hold_max"] == 0).all() and (o1["hold_sum"] == 0).all()


def test_extra_bus_has_one_more_bus_and_the_same_draws():
    p = Params(); pe = case_params(p, "extra_bus")
    assert pe.buses == p.buses + 1 and pe.h_ref_s == p.h_ref_s and pe.travel_mean_s == p.travel_mean_s
    assert pe.sched_loop_s == p.sched_loop_s
    o, draws_e = sim(pe, "none", runs=2)
    assert o["visit_count"].shape == (2, 7) and (o["visit_count"] > 50).all()
    assert (o["logt"][:, 6] < 1e6).any()
    d6 = draws(SEED, p, 2)
    for a, b in zip(d6, draws_e):
        assert np.array_equal(a, b)


def test_paired_draws_identical_across_policies_and_variants():
    p = Params()
    E0, Z0, U0 = draw(SEED, 5, p)
    for q in (p.with_(lam_per_min=0.7), p.with_(cv=0.25), p.with_(buses=7), p.with_(board_s=4.0), p.with_(hold_f=0.85)):
        E1, Z1, U1 = draw(SEED, 5, q)
        assert np.array_equal(E0, E1) and np.array_equal(Z0, Z1) and np.array_equal(U0, U1)
    D, _ = draws(SEED, p, 8)[0], 0
    assert np.array_equal(D[5], E0)                                  # run 5 is the same inside any batch
    assert np.array_equal(draws(SEED, p, 3, start=5)[0][0], E0)


def test_inspection_paradox_formula_on_synthetic_headways():
    rng = np.random.default_rng(1)
    for h in (np.full(200000, 8.0), rng.exponential(8.0, 200000), rng.choice([1.0, 15.0], 200000), rng.gamma(4.0, 2.0, 200000)):
        t = np.concatenate([[0.0], np.cumsum(h)])
        u = rng.uniform(0, t[-1], 2_000_000)
        i = np.searchsorted(t, u, side="right")
        wait = (t[i] - u)[i < t.size].mean() if (i < t.size).all() else (t[np.minimum(i, t.size - 1)] - u).mean()
        cv2 = h.var() / h.mean() ** 2
        assert wait == pytest.approx(h.mean() / 2 * (1 + cv2), rel=0.01)
    # even spacing: wait is exactly half the headway; Poisson headways: exactly the headway
    assert 8.0 / 2 * (1 + 0.0) == 4.0 and 8.0 / 2 * (1 + 1.0) == 8.0


def test_model_waits_follow_the_formula_when_capacity_does_not_bind():
    p = Params(cap=100000); o, _ = sim(p, "none", runs=40)
    exact = o["g_sq"] / (o["g_sum"] + o["stay_sum"])
    obs = o["meas_wsum"] / o["meas_board"]
    assert obs.mean() == pytest.approx(exact.mean(), rel=0.02)
    assert np.corrcoef(obs, exact)[0, 1] > 0.9


def test_bunching_emerges_without_control_and_not_with_it():
    p = Params(); a, _ = sim(p, "none", runs=20); h, _ = sim(p, "headway_hold", runs=20)
    assert a["any_bunch_ever"].mean() > 0.9 and a["bunch_time_share"].mean() > 0.4
    assert h["bunch_time_share"].mean() < 0.05
    assert (a["meas_wsum"] / a["meas_board"]).mean() > 1.3 * (p.h_ref_s / 2)


def test_demand_zero_means_nobody_boards_and_buses_do_not_stop():
    p = Params(lam_per_min=0.0, load0=0); o, _ = sim(p, "none", runs=2)
    assert (o["boarded_all"] == 0).all() and (o["meas_board"] == 0).all()
    assert np.allclose(o["logd"][o["logt"] < 1e6], o["logt"][o["logt"] < 1e6])      # zero dwell


def test_paired_helper():
    a = np.array([1.0, 2.0, 3.0, 4.0]); b = np.array([2.0, 2.0, 2.0, 6.0])
    r = paired(a, b)
    assert r["share_a_lower"] == 0.5 and r["share_tie"] == 0.25 and r["share_b_lower"] == 0.25
    assert r["mean_b_minus_a"] == pytest.approx(0.5)


def test_load_statistics_rider_weighted_exceeds_bus_weighted():
    p = Params(); o, _ = sim(p, "none", runs=10)
    bus = o["load_sum"] / o["visits"]; pax = o["board_load"] / o["boarders"]
    assert (pax > bus).all()
