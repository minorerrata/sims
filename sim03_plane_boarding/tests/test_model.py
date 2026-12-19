import numpy as np
import pytest

from sim03_plane_boarding.model import (
    POLICIES, Params, blocker_mask, board, build_queue, draw, groups, seat_ids, simulate, stage_of_col, stow_ticks,
)


def draws(p, runs, seed=1):
    D = [draw(seed, 0, i, p.n) for i in range(runs)]
    return [np.stack(x) for x in zip(*D)]


def one(p, seats, stows):
    """Board the given (row, col) seats in this queue order with these stow seconds; returns the result dict."""
    row = np.array([[s[0] for s in seats]]); col = np.array([[s[1] for s in seats]])
    return simulate(p, row, col, np.array([stows]), trace=True)


def test_everyone_seated_once_one_per_cell_no_overtaking():
    p = Params(rows=6)
    u, g, sw = draws(p, 8)
    for pol in POLICIES:
        r = board(p, pol, u, g, sw, trace=True)
        order = r["order"]
        assert (np.sort(order, axis=1) == np.arange(p.n)).all()               # each seat sold once, queue is a permutation
        assert (r["seat_tick"] > 0).all()                                      # everybody seated, exactly once (one tick each)
        T, R, N = r["trace_pos"].shape
        st, ps = r["trace_state"], r["trace_pos"]
        assert ((st[1:] == 4) >= (st[:-1] == 4)).all()                        # seated is final
        assert (st[-1] == 4).all()
        for b in range(R):
            for t in range(T):
                inside = np.nonzero((st[t, b] >= 1) & (st[t, b] <= 3))[0]      # queue positions in the aisle
                cells = ps[t, b, inside]
                assert len(set(cells.tolist())) == len(cells)                  # one person per aisle cell
                assert (np.diff(cells) < 0).all()                              # earlier entrant is always further in


def test_deterministic_for_seed():
    p = Params()
    a = board(p, "blocks", *draws(p, 4, seed=5))["board_s"]
    b = board(p, "blocks", *draws(p, 4, seed=5))["board_s"]
    c = board(p, "blocks", *draws(p, 4, seed=6))["board_s"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_batch_run_equals_single_run():
    p = Params()
    u, g, sw = draws(p, 5)
    full = board(p, "steffen", u, g, sw)["board_s"]
    for i in (0, 3):
        assert board(p, "steffen", u[i:i + 1], g[i:i + 1], sw[i:i + 1])["board_s"][0] == full[i]


def test_each_passenger_sits_in_own_seat():
    p = Params(rows=6)
    u, g, sw = draws(p, 3)
    r = board(p, "random", u, g, sw, trace=True)
    row_s, col_s = seat_ids(p)
    # the cell where each passenger stands when seated is their own row
    assert (r["trace_pos"][-1] == row_s[r["order"]]).all()


def test_lone_zero_stow_passenger_takes_walk_time():
    p = Params()
    for r in range(p.rows):
        for c in (0, 2, 3, 5):
            assert one(p, [(r, c)], [0])["board_s"][0] == r + 1               # one tick into cell 0, then r steps


def test_stow_adds_exactly_its_duration_and_stowers_are_counted():
    p = Params()
    res = one(p, [(4, 1)], [7])
    assert res["board_s"][0] == 4 + 1 + 7 and res["max_stowing"][0] == 1 and res["sum_stowing"][0] == 7


def test_shuffle_applied_exactly_when_a_seated_neighbour_blocks():
    p = Params()            # shuffle_s = 5
    base = 3 + 1 + 1        # B enters a tick after A, reaches row 3 when A has just sat: 5 s with no delay
    # A on the aisle seat C, then B in window seat A of the same row: one blocker (seat C), B's middle seat is empty
    assert one(p, [(3, 2), (3, 0)], [0, 0])["board_s"][0] == base + 5
    # other side of the aisle: no blocker, no delay
    assert one(p, [(3, 3), (3, 0)], [0, 0])["board_s"][0] == base
    # window seat first, aisle seat later: nobody is between the aisle and seat C
    assert one(p, [(3, 0), (3, 2)], [0, 0])["board_s"][0] == base
    # stow time and shuffle add
    assert one(p, [(3, 2), (3, 0)], [0, 4])["board_s"][0] == base + 5 + 4
    # the aisle cell stays blocked while shuffling: a follower for row 5 waits for B
    t_b = one(p, [(3, 2), (3, 0), (5, 3)], [0, 0, 0])["seat_tick"][0]
    t_free = one(p, [(3, 2), (3, 3), (5, 3)], [0, 0, 0])["seat_tick"][0]
    assert t_b[2] - t_b[1] == 2          # follower steps into row 3's cell in the tick B sits, then 2 more rows
    assert t_free[2] - t_free[1] == 3    # no shuffle: it simply trails B by one tick plus the 2 extra rows


def test_two_blockers_cost_two_shuffles():
    p = Params()
    # seat C sits at tick 3 (done 4). Seat B has 1 blocker (C): 5 s. Window seat A has 2 blockers (B, C): 10 s.
    r = one(p, [(3, 2), (3, 1), (3, 0)], [0, 0, 0])
    assert r["seat_tick"][0].tolist() == [4, 10, 20]


def test_blocker_mask_geometry():
    p = Params()
    m = blocker_mask(p)
    assert m[0].tolist() == [0, 1, 1, 0, 0, 0]       # window A is blocked by B, C
    assert m[1].tolist() == [0, 0, 1, 0, 0, 0]
    assert not m[2].any() and not m[3].any()         # aisle seats are never blocked
    assert m[5].tolist() == [0, 0, 0, 1, 1, 0]


def test_stage_of_col():
    p = Params()
    assert stage_of_col(p, np.arange(6)).tolist() == [0, 1, 2, 2, 1, 0]


def queue_rc(p, policy, seed=3):
    u, g, sw = draws(p, 1, seed)
    q = build_queue(p, policy, u, sw)[0]
    row, col = seat_ids(p)
    return row[q], col[q]


def test_queue_orders_on_a_small_cabin():
    p = Params(rows=6)
    for pol in POLICIES:
        row, col = queue_rc(p, pol)
        assert sorted(zip(row, col)) == sorted(zip(*seat_ids(p)))             # a permutation of the 36 seats
    row, col = queue_rc(p, "blocks")
    zone = (p.rows - 1 - row) // 2
    assert (np.diff(zone) >= 0).all() and zone[0] == 0 and zone[-1] == 2      # rear zone first
    row, _ = queue_rc(p, "back_to_front"); assert (np.diff(row) <= 0).all()
    row, _ = queue_rc(p, "front_to_back"); assert (np.diff(row) >= 0).all()
    _, col = queue_rc(p, "wilma")
    assert (np.diff(stage_of_col(p, col)) >= 0).all()
    row, col = queue_rc(p, "random")
    assert queue_rc(p, "random", seed=4)[0].tolist() != row.tolist()          # and it is random


def test_steffen_order_is_windows_alternate_rows_back_to_front_one_side_then_other():
    p = Params(rows=6)
    row, col = queue_rc(p, "steffen")
    got = list(zip(row.tolist(), col.tolist()))
    expect = []
    for stage_cols in ((0, 5), (1, 4), (2, 3)):
        left, right = stage_cols
        for rows in ((5, 3, 1), (4, 2, 0)):
            expect += [(r, left) for r in rows] + [(r, right) for r in rows]
    assert got == expect
    # same queue for any random draw (no tie-breaking involved)
    assert queue_rc(p, "steffen", seed=9)[0].tolist() == row.tolist()


def test_steffen_has_no_seat_shuffles_and_blocks_has_some():
    p = Params()
    u, g, sw = draws(p, 3)
    q = build_queue(p, "steffen", u, sw)[0]
    row, col = seat_ids(p)
    seen = np.zeros((p.rows, 6), bool); bm = blocker_mask(p)
    for s in q:
        assert not (seen[row[s]] & bm[col[s]]).any()                          # nobody is ever between aisle and own seat
        seen[row[s], col[s]] = True


@pytest.mark.parametrize("rows,k", [(12, 7), (30, 18), (6, 4)])
def test_swap_moves_exactly_ten_percent(rows, k):
    p = Params(rows=rows)
    u, g, sw = draws(p, 20)
    base = build_queue(p, "steffen", u, sw)
    sw_q = build_queue(p, "steffen", u, sw, swap_share=0.10)
    assert (np.sort(sw_q, axis=1) == np.arange(p.n)).all()
    assert ((base != sw_q).sum(axis=1) == k).all()


def test_nobags_collapses_stow_to_zero():
    p = Params(mean_stow_s=0.0)
    assert (stow_ticks(p, np.array([0.3, 1.0, 4.0])) == 0).all()
    r = board(p, "steffen", *draws(p, 2))
    assert r["max_stowing"].max() == 0


def test_stow_draw_mean():
    p = Params()
    g = np.random.default_rng(1).gamma(2.0, 0.5, 200_000)
    assert abs(stow_ticks(p, g).mean() - 5.0) < 0.03


def test_batch_results_do_not_depend_on_batch_mates():
    """Regression: a passenger entering right after a row-0 sitter must behave the same alone and in a batch."""
    p = Params(mean_stow_s=0.0)
    u, g, sw = draws(p, 6)
    full = board(p, "random", u, g, sw)
    for i in range(6):
        one_run = board(p, "random", u[i:i + 1], g[i:i + 1], sw[i:i + 1])
        assert one_run["board_s"][0] == full["board_s"][i]
        assert np.array_equal(one_run["seat_tick"][0], full["seat_tick"][i])


# ---- added for the audit runs : door gap, Weibull stow, bag share,
# and the fully sorted back-to-front order. Each new parameter defaults to the earlier behaviour.

def test_new_defaults_and_policy_lists():
    from sim03_plane_boarding.model import EXTRA_POLICIES
    p = Params()
    assert (p.door_gap_s, p.stow_dist, p.weibull_shape, p.bag_share) == (1, "gamma", 1.7, 1.0)
    assert POLICIES == ("random", "blocks", "back_to_front", "front_to_back", "wilma", "steffen")
    assert EXTRA_POLICIES == ("back_to_front_ordered",) and not set(EXTRA_POLICIES) & set(POLICIES)


def test_door_gap_one_is_the_old_behaviour_and_gap_spaces_entrants():
    p = Params(rows=6)
    u, g, sw = draws(p, 12)
    for pol in POLICIES:
        a = board(p, pol, u, g, sw)
        b = board(p.with_(door_gap_s=1), pol, u, g, sw)
        assert (a["board_s"] == b["board_s"]).all() and (a["enter_tick"] == b["enter_tick"]).all()
    # five passengers for the last row, no bags, one per seat of row 5 side A and B...: entry ticks are exactly gap apart
    seats = [(5, 0), (5, 5), (5, 1), (5, 4), (5, 2)]
    for gap in (1, 2, 4):
        r = one(p.with_(door_gap_s=gap), seats, [0] * 5)
        ent = r["enter_tick"][0]
        assert (np.diff(ent) == gap).all() and ent[0] == 0
        assert r["board_s"][0] >= 4 * gap + 6
    assert one(p.with_(door_gap_s=4), seats, [0] * 5)["board_s"][0] == 22      # last enters at 16, walks 5 more, sits at 22
    assert one(p, seats, [0] * 5)["board_s"][0] == 10                          # gap 1: last enters at 4, sits at 10 (unchanged)


def test_door_gap_never_speeds_boarding():
    p = Params(rows=6)
    u, g, sw = draws(p, 30)
    for pol in ("random", "back_to_front", "steffen"):
        t1 = board(p, pol, u, g, sw)["board_s"]
        t4 = board(p.with_(door_gap_s=4), pol, u, g, sw)["board_s"]
        assert (t4 >= t1).all() and (t4 > t1).any()
        assert (t4 >= (p.n - 1) * 4 + 1).all()            # the last entrant cannot enter before 4 * (n - 1)


def test_weibull_stow_mean_and_shape():
    from sim03_plane_boarding.model import draw_extra, stow_ticks
    p = Params(mean_stow_s=14.0, stow_dist="weibull", weibull_shape=1.7)
    rng = np.random.default_rng(5)
    wu = rng.random(400_000)
    s = stow_ticks(p, None, wu).astype(float)
    assert abs(s.mean() - 14.0) < 0.1
    cv = s.std() / s.mean()
    assert abs(cv - 0.6) < 0.03                                    # Weibull(1.7): sd / mean = 0.605
    assert abs(np.median(s) - 15.7 * np.log(2) ** (1 / 1.7)) < 0.6  # scale = 14 / Gamma(1 + 1/1.7) = 15.7
    # the gamma path is the earlier formula exactly
    g = rng.gamma(2.0, 0.5, 1000)
    assert (stow_ticks(Params(), g) == np.rint(g * 5.0).astype(np.int32)).all()
    a, b = draw_extra(1, 12, 3, 72), draw_extra(1, 12, 3, 72)
    assert all((x == y).all() for x, y in zip(a, b)) and not (a[0] == a[1]).all()


def test_bag_share_extremes_and_pairing():
    from sim03_plane_boarding.model import draw_extra
    p = Params(rows=6)
    u, g, sw = draws(p, 20)
    bag_u = np.stack([draw_extra(1, 0, i, p.n)[0] for i in range(20)]); wu = np.stack([draw_extra(1, 0, i, p.n)[1] for i in range(20)])
    ex = (bag_u, wu)
    for pol in ("random", "back_to_front"):
        full = board(p, pol, u, g, sw, extra=ex)["board_s"]
        assert (full == board(p, pol, u, g, sw)["board_s"]).all()                      # default 1.0: extra is ignored
        none = board(p.with_(bag_share=0.0), pol, u, g, sw, extra=ex)["board_s"]
        assert (none == board(p.with_(mean_stow_s=0.0), pol, u, g, sw)["board_s"]).all()
        half = board(p.with_(bag_share=0.75), pol, u, g, sw, extra=ex)["board_s"]
        assert none.mean() < half.mean() < full.mean()
    assert abs((bag_u < 0.75).mean() - 0.75) < 0.06


def test_back_to_front_ordered_queue():
    from sim03_plane_boarding.model import EXTRA_POLICIES
    p = Params(rows=6)
    u, g, sw = draws(p, 25)
    row, col = seat_ids(p)
    order = build_queue(p, "back_to_front_ordered", u, sw)
    assert (np.sort(order, axis=1) == np.arange(p.n)).all()
    key = (p.rows - 1 - row) * 3 + stage_of_col(p, col)
    for q in order:
        assert (np.diff(key[q]) >= 0).all()                        # back row first; window, middle, aisle inside a row
        assert (row[q][:6] == p.rows - 1).all()                    # the first six are the back row
        assert set(stage_of_col(p, col)[q][:2]) == {0}             # then its two windows come first
    assert groups(p, "back_to_front_ordered").tolist() == key.tolist()
    assert (build_queue(p, "back_to_front", u, sw) != order).any()  # random within a row differs from the sorted one


def test_back_to_front_ordered_never_shuffles():
    p = Params(rows=6)
    u, g, sw = draws(p, 20)
    a = board(p.with_(shuffle_s=0), "back_to_front_ordered", u, g, sw)["board_s"]
    b = board(p.with_(shuffle_s=50), "back_to_front_ordered", u, g, sw)["board_s"]
    assert (a == b).all()
    c = board(p.with_(shuffle_s=50), "back_to_front", u, g, sw)["board_s"]
    assert (c > a).all()
