import math

import numpy as np
import pytest

from sim06_escalator import model as M
from sim06_escalator.run import crossings, w_e7, run_cell

V, L = 0.72, 48.0
H_S = 0.8 / V                  # stander headway, 1.111 s
RIDE_S = L / V                 # 66.667 s
H_W = 1.2 / (V + 0.6)          # walker headway, 0.909 s
RIDE_W = L / (V + 0.6)         # 36.364 s


def hand(types, arr=None, **extra):
    """Hand-built draws: types is a list of 'w'/'s'; u_type chosen so that w=0.5 splits them; walker speed fixed 0.6."""
    n = len(types)
    D = {"arr": np.zeros((n, 1)) if arr is None else np.array(arr, float).reshape(n, 1),
         "u_type": np.array([0.1 if t == "w" else 0.9 for t in types]).reshape(n, 1)}
    for k in ("z_speed", "u_fat", "u_stop", "u_leak", "u_comp", "z_jit"):
        D[k] = np.full((n, 1), 0.5 if k.startswith("u_") else 0.0)
    D.update(extra)
    return D, np.full((n, 1), 0.6)


def test_determinism():
    a = M.draws(7, "crowd", 500, 50, 20, 0); b = M.draws(7, "crowd", 500, 50, 20, 0); c = M.draws(8, "crowd", 500, 50, 20, 0)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["u_type"], c["u_type"])
    P = {"w": 0.4, "p_fatigue": 0.1, "leak": 0.1, "jitter_cv": 0.2, "compliance": 0.8}
    for pol in "AB":
        s1 = M.simulate(pol, a, P); s2 = M.simulate(pol, b, P)
        assert np.array_equal(s1["exit"], s2["exit"]) and np.array_equal(s1["lane"], s2["lane"])
    r1 = run_cell("crowd", 100, {}, 30); r2 = run_cell("crowd", 100, {}, 30)
    assert r1 == r2


def test_paired_draws_do_not_depend_on_parameters():
    D = M.draws(7, "stream", 60, M.stream_n(60), 10, 0)
    before = {k: v.copy() for k, v in D.items()}
    M.simulate("A", D, {"w": 0.2}); M.simulate("B", D, {"w": 0.9, "p_fatigue": 0.5})
    assert all(np.array_equal(before[k], D[k]) for k in D)


@pytest.mark.parametrize("kind,size,n", [("crowd", 300, 300), ("stream", 120, M.stream_n(120))])
@pytest.mark.parametrize("P", [{}, {"w": 0.7, "p_fatigue": 0.2, "leak": 0.3, "compliance": 0.7, "jitter_cv": 0.3}])
def test_conservation_everyone_who_queues_arrives(kind, size, n, P):
    D = M.draws(3, kind, size, n, 12, 0)
    for pol in "AB":
        S = M.simulate(pol, D, P)
        act = S["act"]
        assert act.sum() > 0
        assert np.isfinite(S["exit"][act]).all() and np.isfinite(S["entry"][act]).all()
        assert np.isnan(S["exit"][~act]).all()
        assert (S["entry"][act] >= D["arr"][act] - 1e-9).all()
        assert (S["exit"][act] > S["entry"][act]).all()
        m = M.metrics(S)
        assert (m["n"] == act.sum(0)).all()
        # one lane per person, and within a lane nobody overtakes: exit times rise along the arrival order
        for r in range(12):
            for l in (0, 1):
                idx = act[:, r] & (S["lane"][:, r] == l)
                assert (np.diff(S["exit"][idx, r]) >= -1e-9).all() and (np.diff(S["entry"][idx, r]) >= -1e-9).all()
        assert (m["clear_s"] >= np.nanmax(S["exit"], 0) - 1e-9).all()


def test_hand_case_three_standers():
    D, u = hand("sss")
    A = M.simulate("A", D, {"w": 0.5}, u)          # no walkers: all in the right lane, one after another
    assert A["lane"].ravel().tolist() == [1, 1, 1]
    assert A["entry"].ravel() == pytest.approx([0, H_S, 2 * H_S])
    assert A["exit"].ravel() == pytest.approx([RIDE_S, RIDE_S + H_S, RIDE_S + 2 * H_S])
    B = M.simulate("B", D, {"w": 0.5}, u)          # two lanes: person 3 waits for lane 0 again
    assert B["lane"].ravel().tolist() == [0, 1, 0]
    assert B["exit"].ravel() == pytest.approx([RIDE_S, RIDE_S, RIDE_S + H_S])


def test_hand_case_walkers_and_a_walker_behind_a_stander():
    D, u = hand("ww")
    A = M.simulate("A", D, {"w": 0.5}, u)
    assert A["lane"].ravel().tolist() == [0, 0]
    assert A["exit"].ravel() == pytest.approx([RIDE_W, RIDE_W + H_W])
    # walker held by a slower leader: stander in the left lane (B, lane 0 free first by tie), walker second goes to lane 1 -> not held;
    # so build the hold directly: two people in one lane, stander then walker, via A with leak forcing the stander left.
    D, u = hand("sw", arr=[0.0, 0.0])
    D["u_leak"] = np.zeros((2, 1))
    S = M.simulate("A", D, {"w": 0.5, "leak": 1.0}, u)
    # stander: e0 == e1 (tie) -> right lane; walker -> left lane, so not held
    assert S["lane"].ravel().tolist() == [1, 0]
    assert S["exit"].ravel() == pytest.approx([RIDE_S, RIDE_W])
    # a walker who ignores B's rule queues behind a stander in lane 0 and is held to the stander's pace (exit rule)
    D, u = hand("ssw")
    S = M.simulate("B", D, {"w": 0.5, "compliance": 0.0}, u)
    assert S["walking"].ravel().tolist() == [False, False, True]
    assert S["lane"].ravel().tolist() == [0, 1, 0]
    assert S["entry"][2, 0] == pytest.approx(H_W)
    assert S["exit"][2, 0] == pytest.approx(RIDE_S + 1.2 / V)       # not RIDE_W + H_W = 37.3 s


def test_loop_equals_closed_form_pipeline_for_one_lane():
    rng = np.random.default_rng(1)
    n = 80
    D = M.draws(5, "crowd", 80, n, 1, 0)
    D["arr"] = np.sort(rng.uniform(0, 60, (n, 1)), axis=0)
    S = M.simulate("A", D, {"w": 1.0})              # everyone walks, left lane only
    assert (S["lane"] == 0).all()
    u = M.speeds(D["z_speed"], 0.6, 0.15).ravel()
    h = 1.2 / (V + u); T = L / (V + u); vex = V + u
    d = 1.2 / np.minimum(vex, np.r_[np.inf, vex[:-1]])
    e, x = M.pipeline_exit(D["arr"].ravel(), h, T, d)
    assert S["entry"].ravel() == pytest.approx(e); assert S["exit"].ravel() == pytest.approx(x)


def test_analytic_saturated_case_matches_the_formula():
    """Crowd N = 500, fixed walker speed, no jitter: clear time is exactly the lane formula for the realised walker count."""
    D = M.draws(11, "crowd", 500, 500, 20, 0)
    u = np.full((500, 20), 0.6)
    A = M.simulate("A", D, {"w": 0.4}, u); B = M.simulate("B", D, {"w": 0.4}, u)
    nw = A["wtype"].sum(0); ns = 500 - nw
    clearA = np.maximum(RIDE_S + (ns - 1) * H_S, RIDE_W + (nw - 1) * H_W)
    assert np.nanmax(A["exit"], 0) == pytest.approx(clearA)
    # B: two stander lanes, greedy: ceil(500/2) people in the busier lane
    assert np.nanmax(B["exit"], 0) == pytest.approx(RIDE_S + 249 * H_S)
    assert (np.nanmax(B["exit"], 0) < np.nanmax(A["exit"], 0)).all()


def test_low_demand_walkers_never_slower_under_A():
    c = run_cell("stream", 20, {}, 200)
    assert c["share_walkers_faster_under_A"] == 1.0
    assert c["diff_A_minus_B"]["t_walker"]["mean"] < -20            # about 30 s saved on a 24 m rise (E11)
    assert abs(c["diff_A_minus_B"]["t_stander"]["mean"]) < 3        # standers barely affected when nothing queues


def test_fatigue_blocks_the_walking_lane_never_helps():
    base = run_cell("crowd", 300, {"w": 0.45}, 100)
    tired = run_cell("crowd", 300, {"w": 0.45, "p_fatigue": 0.2}, 100)
    assert tired["A"]["clear_s"]["mean"] >= base["A"]["clear_s"]["mean"]
    assert tired["B"]["clear_s"]["mean"] == pytest.approx(base["B"]["clear_s"]["mean"])


def test_crossings_and_coupling():
    ws = [0.1, 0.2, 0.3, 0.4]
    assert crossings(ws, [5, 1, -1, 3]) == {"w_lo": 0.25, "w_hi": pytest.approx(0.325, abs=1e-4)}
    assert w_e7(5) == 0.65 and w_e7(24) == 0.40 and w_e7(30) == 0.40 and 0.40 < w_e7(10) < 0.65
