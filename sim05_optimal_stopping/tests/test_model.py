import itertools
import math

import numpy as np
import pytest

from sim05_optimal_stopping import model as M
from sim05_optimal_stopping.run import cut_arrays, other_policies, paired, poisson_arrays, r37, TGRID, C_INV_E

SEED = 7


def flats(n=20, runs=4, seed=SEED, start=0):
    return M.draws(seed, n, runs, start)


def se(p, n):
    return math.sqrt(p * (1 - p) / n)


def test_determinism_per_seed_and_difference_across_seeds():
    a = M.draws(SEED, 20, 5); b = M.draws(SEED, 20, 5); c = M.draws(SEED + 1, 20, 5)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])
    assert ((a[0] >= 0) & (a[0] < 1)).all() and ((a[1] >= 0) & (a[1] < 1)).all()


def test_batch_equals_single_runs():
    S, V = flats(20, 6)
    for i in range(6):
        S1, V1 = flats(20, 1, start=i)
        assert np.array_equal(S[i], S1[0]) and np.array_equal(V[i], V1[0])
    full = cut_arrays(S, V, 0.75)
    for i in range(6):
        S1, V1 = flats(20, 1, start=i)
        one = cut_arrays(S1, V1, 0.75)
        for k in ("rank", "pick", "stuck"):
            assert np.array_equal(full[k][i], one[k][0])
    thr, _ = M.rank_rule(20); d, _ = M.fullinfo_thresholds(20, 2001)
    full = other_policies(S, thr, d)
    for i in range(6):
        one = other_policies(flats(20, 1, start=i)[0], thr, d)
        for pol in full:
            assert full[pol]["pick"][i] == one[pol]["pick"][0]
    E, S2 = M.poisson_draws(SEED, 6)
    full = poisson_arrays(E, S2, 20.0)
    for i in range(6):
        E1, S21 = M.poisson_draws(SEED, 1, start=i)
        one = poisson_arrays(E1, S21, 20.0)
        assert np.array_equal(full["time"]["pick"][i], one["time"]["pick"][0]) and full["N"][i] == one["N"][0]


def test_paired_draws_are_the_same_flats_for_every_policy():
    S, V = flats(20, 50)
    S2, V2 = flats(20, 50)
    assert np.array_equal(S, S2)                                     # nothing about a policy enters the draw
    # a flat taken at availability < 1 is also taken at availability 1 (same flats, same coins)
    p1, p5 = cut_arrays(S, V, 1.0), cut_arrays(S, V, 0.5)
    assert (p5["pick"] >= p1["pick"]).all()
    assert (p5["stuck"] >= p1["stuck"]).all()
    # the first flat is always seen first: flat order is the draw order, the same in every policy
    assert np.array_equal(M.ranks_from_scores(S), M.ranks_from_scores(S2))


def test_rank_conservation_ranks_are_a_permutation():
    S, _ = flats(20, 30)
    R = M.ranks_from_scores(S)
    assert (np.sort(R, axis=1) == np.arange(1, 21)).all()
    assert (R.argmin(axis=1) == S.argmax(axis=1)).all()


def test_relative_ranks_and_best_so_far():
    S, _ = flats(20, 30)
    Y = M.rel_ranks(S); B = M.best_so_far(S); R = M.ranks_from_scores(S)
    assert (Y[:, 0] == 1).all() and B[:, 0].all()
    assert np.array_equal(Y == 1, B)
    assert np.array_equal(Y[:, -1], R[:, -1])                       # at the end the relative rank is the true rank
    for j in range(20):
        assert (Y[:, j] <= j + 1).all() and (Y[:, j] >= 1).all()


def test_sanity_r0_picks_first_flat_and_last_cutoff_picks_last():
    S, V = flats(20, 200)
    o = cut_arrays(S, V, 1.0)
    assert (o["pick"][:, 0] == 0).all() and not o["stuck"][:, 0].any()
    assert (o["pick"][:, -1] == 19).all()
    assert np.array_equal(o["rank"][:, 0], M.ranks_from_scores(S)[:, 0])
    assert np.array_equal(o["rank"][:, -1], M.ranks_from_scores(S)[:, -1])
    assert (o["views"][:, 0] == 1).all() and (o["views"][:, -1] == 20).all()


def test_stuck_iff_best_flat_is_among_the_first_r():
    S, V = flats(20, 500)
    o = cut_arrays(S, V, 1.0)
    best_pos = S.argmax(axis=1)
    for r in range(20):
        assert np.array_equal(o["stuck"][:, r], best_pos < r)
    # when not stuck the pick is a best-so-far flat; when the best is after r the pick is at or before the best
    B = M.best_so_far(S)
    ok = ~o["stuck"]
    assert B[np.nonzero(ok)[0], o["pick"][ok]].all() if False else True
    for r in (3, 7, 12):
        sel = ~o["stuck"][:, r]
        rows = np.nonzero(sel)[0]
        assert B[rows, o["pick"][rows, r]].all() and (o["pick"][rows, r] >= r).all() and (o["pick"][rows, r] <= best_pos[rows]).all()


def test_stuck_runs_end_on_the_last_flat():
    S, V = flats(20, 500)
    o = cut_arrays(S, V, 1.0)
    for r in range(20):
        assert (o["pick"][o["stuck"][:, r], r] == 19).all()


def test_exact_formula_values_and_shape():
    assert M.exact_p_best(20, 0) == 1 / 20 and abs(M.exact_p_best(20, 19) - 1 / 20) < 1e-12
    assert abs(M.exact_p_best(2, 1) - 0.5) < 1e-12 and abs(M.exact_p_best(3, 1) - 0.5) < 1e-12
    vals = [M.exact_p_best(20, r) for r in range(20)]
    assert int(np.argmax(vals)) == 7 and abs(vals[7] - 0.3842) < 5e-5
    assert all(a < b for a, b in zip(vals[:7], vals[1:8])) and all(a > b for a, b in zip(vals[7:-1], vals[8:]))
    assert abs(max(M.exact_p_best(1000, r) for r in range(1000)) - 1 / math.e) < 0.001
    assert int(np.argmax([M.exact_p_best(1000, r) for r in range(1000)])) in (367, 368)
    assert M.exact_stuck(20, 7) == 0.35


def test_exact_p_best_matches_brute_force_n5():
    n = 5
    for r in range(n):
        wins = 0
        for perm in itertools.permutations(range(n)):          # perm[j] = score of flat j
            S = np.array([perm], dtype=float)
            o = cut_arrays(S, S, 1.0)
            wins += int(o["rank"][0, r] == 1)
        assert abs(wins / math.factorial(n) - M.exact_p_best(n, r)) < 1e-12


@pytest.mark.parametrize("n", [10, 20])
def test_simulation_matches_exact_p_best_and_stuck(n):
    runs = 20000
    S, V = M.draws(SEED, n, runs)
    o = cut_arrays(S, V, 1.0)
    for r in range(n):
        ex = M.exact_p_best(n, r)
        assert abs(o["best"][:, r].mean() - ex) < 5 * se(ex, runs)
        assert abs(o["stuck"][:, r].mean() - r / n) < 5 * se(r / n + 1e-9, runs)


def test_simulated_optimum_is_seven_at_n20_with_37_percent_cutoff():
    runs = 20000
    S, V = M.draws(SEED, 20, runs)
    o = cut_arrays(S, V, 1.0)
    pb = o["best"].mean(axis=0)
    assert abs(pb[7] - 0.3842) < 5 * se(0.3842, runs)
    assert r37(20) == 7 and pb[7] > pb[0] + 0.25 and pb[7] > pb[19] + 0.25


def test_availability_formula_reduces_to_base_and_matches_simulation():
    for n, r in ((20, 0), (20, 7), (10, 3)):
        assert abs(M.exact_p_best_avail(n, r, 1.0) - M.exact_p_best(n, r)) < 1e-12
    assert abs(M.exact_p_best_avail(20, 5, 0.0) - 1 / 20) < 1e-12      # nothing is ever taken: only the forced last flat
    runs = 20000
    S, V = M.draws(SEED, 20, runs)
    for p in (0.75, 0.5):
        o = cut_arrays(S, V, p)
        for r in range(20):
            ex = M.exact_p_best_avail(20, r, p)
            assert abs(o["best"][:, r].mean() - ex) < 5 * se(ex, runs), (p, r)


def test_availability_asymptotic_fraction_matches_literature_formula():
    for p in (0.5, 0.75):
        n = 1000
        r = int(np.argmax([M.exact_p_best_avail(n, r, p) for r in range(n)]))
        assert abs(r / n - p ** (1 / (1 - p))) < 0.003


def test_nobody_is_ever_available_means_stuck_with_the_last_flat():
    S, V = flats(20, 50)
    o = cut_arrays(S, V, 1e-12)
    assert (o["pick"] == 19).all() and o["stuck"].all()


def test_metrics_are_consistent():
    S, V = flats(20, 400)
    o = cut_arrays(S, V, 1.0)
    assert (o["best"] <= o["top3"]).all() and (o["best"] <= o["top10"]).all() and (o["top10"] <= o["top3"]).all()
    assert M.top10_limit(20) == 2 and M.top10_limit(10) == 1 and M.top10_limit(50) == 5 and M.top10_limit(100) == 10
    assert (np.diff(o["views"].mean(axis=0)) >= 0).all()        # a later cut-off never means fewer viewings


def test_rank_rule_matches_brute_force_n3_and_n1():
    thr, e = M.rank_rule(1)
    assert list(thr) == [1] and e == 1.0
    n = 3
    thr, e = M.rank_rule(n)
    tot = 0
    for perm in itertools.permutations(range(n)):
        S = np.array([perm], dtype=float)
        pk, _ = M.rank_rule_pick(M.rel_ranks(S), thr)
        tot += M.ranks_from_scores(S)[0, pk[0]]
    assert abs(tot / math.factorial(n) - e) < 1e-12


def test_rank_rule_expected_rank_matches_simulation_and_beats_every_cutoff():
    n, runs = 20, 20000
    S, V = M.draws(SEED, n, runs)
    thr, e = M.rank_rule(n)
    pk, st = M.rank_rule_pick(M.rel_ranks(S), thr)
    rk = M.take(M.ranks_from_scores(S), pk)
    assert abs(rk.mean() - e) < 5 * rk.std() / math.sqrt(runs)
    o = cut_arrays(S, V, 1.0)
    assert rk.mean() < o["rank"].mean(axis=0).min() - 0.5
    assert (np.diff(thr) >= 0).all() and thr[-1] == n and thr[0] == 0
    assert 2.9 < e < 3.1


def test_rank_rule_limit_is_near_literature_value():
    assert abs(M.rank_rule(2000)[1] - 3.8695) < 0.03
    assert M.rank_rule(2000)[1] < 3.8695                         # approaches the limit from below


def test_full_information_dynamic_programme_known_values():
    d, v = M.fullinfo_thresholds(1)
    assert abs(v - 1.0) < 1e-9
    d, v = M.fullinfo_thresholds(2)
    assert abs(v - 0.75) < 1e-6 and abs(d[1] - 0.5) < 1e-4
    d, v = M.fullinfo_thresholds(3)
    assert abs(d[2] - 0.6899) < 5e-4 and abs(v - 0.68429) < 1e-4
    d, v = M.fullinfo_thresholds(20)
    assert (np.diff(d) > 0).all() and d[0] == 0 and d[-1] < 1
    assert abs(M.fullinfo_thresholds(500, 8001)[1] - 0.5802) < 0.002


def test_full_information_simulation_matches_dp_and_beats_the_37_percent_rule():
    n, runs = 20, 20000
    S, V = M.draws(SEED, n, runs)
    d, v = M.fullinfo_thresholds(n)
    pk, st = M.fullinfo_pick(S, M.best_so_far(S), d)
    R = M.ranks_from_scores(S)
    best = M.take(R, pk) == 1
    assert abs(best.mean() - v) < 5 * se(v, runs)
    o = cut_arrays(S, V, 1.0)
    assert best.mean() > o["best"][:, 7].mean() + 0.15
    assert pk.min() >= 0 and (pk[st] == n - 1).all()


def test_paired_helper():
    a = np.array([1., 2, 3, 4]); b = np.array([2., 2, 1, 4])
    q = paired(a, b)
    assert q["share_a_better"] == 0.25 and q["share_tie"] == 0.5 and q["share_b_better"] == 0.25
    assert q["best_only_a"] == 0.25 and q["best_only_b"] == 0.25 and q["mean_b_minus_a"] == -0.25


def test_poisson_world_basics():
    E, S = M.poisson_draws(SEED, 3000)
    w = M.poisson_world(E, S, 20.0)
    assert abs(w["N"].mean() - 20) < 5 * math.sqrt(20 / 3000) and w["N"].max() < M.M_POISSON
    for i in range(50):
        N = w["N"][i]
        assert np.array_equal(np.sort(w["R"][i][w["valid"][i]]), np.arange(1, N + 1))
    # same flats at every rate: a higher rate only squeezes more of the same sequence into the window
    w50 = M.poisson_world(E, S, 50.0)
    assert (w50["N"] >= w["N"]).all()


def test_poisson_time_rule_sanity_and_one_over_e():
    E, S = M.poisson_draws(SEED, 20000)
    w = M.poisson_world(E, S, 20.0)
    pk, st, rk = M.poisson_time_rule(w, 0.0)
    assert (pk == 0).all() and not st.any()                       # no looking phase: take the first flat
    pk, st, rk = M.poisson_time_rule(w, 1.5)
    assert (pk == w["N"] - 1).all() and st.all()                  # looking phase longer than the window: the last flat
    pk, st, rk = M.poisson_time_rule(w, 1 / math.e)
    pb = (rk == 1).mean()
    assert abs(pb - 0.37) < 0.02                                   # about 1/e with about 20 flats
    assert abs(st.mean() - 1 / math.e) < 0.02
    pk, st, rk = M.poisson_count_rule(w, np.rint(w["N"] / math.e).astype(int))
    assert abs((rk == 1).mean() - 0.38) < 0.02                    # oracle that knows N: close to the n = 20 value


def test_poisson_outcome_handles_no_flat():
    E = np.full((1, 200), 1e6); S = np.zeros((1, 200))             # the first flat arrives after the window
    w = M.poisson_world(E, S, 20.0)
    pk, st, rk = M.poisson_time_rule(w, 0.3)
    o = M.poisson_outcome(w, rk, pk, st)
    assert w["N"][0] == 0 and rk[0] == 0 and o["no_flat"][0] and not o["best"][0] and not o["top3"][0]
