import numpy as np
import pytest

from sim02_phantom_jam.model import (
    Params, analyse, draw_uniforms, front_shift, head_pattern, jam_members, simulate,
)


def U(p, runs, seed=1, steps=None):
    steps = steps or p.duration_s
    return np.stack([draw_uniforms(seed, 0, i, steps, 60) for i in range(runs)])


def test_cars_conserved_no_shared_cell_no_overtaking():
    p = Params()
    X, V = simulate(p, U(p, 6), tap=True, steady=True)
    assert X.shape[2] == p.cars
    for b in range(X.shape[0]):
        for t in range(X.shape[1]):
            assert len(set(X[b, t].tolist())) == p.cars          # one car per cell
    # overtaking would change the cyclic order: gaps (mod ring) must sum to ring - cars and stay >= 0
    gap = (np.roll(X, -1, axis=2) - X - 1) % p.n_cells
    assert (gap >= 0).all() and (gap.sum(axis=2) == p.n_cells - p.cars).all()
    # leader never jumped past: displacement of each car in one step is at most its gap before the step
    disp = (X[:, 1:] - X[:, :-1]) % p.n_cells
    assert (disp <= gap[:, :-1]).all()


def test_speeds_within_bounds():
    p = Params()
    X, V = simulate(p, U(p, 6), tap=True, steady=True)
    assert V.min() >= 0 and V.max() <= p.vmax


def test_free_flow_stationary_and_no_jam_when_p_zero_low_density():
    p = Params(p_hesitate=0.0, cars=10)
    X, V = simulate(p, U(p, 3), steps=400)
    assert (V[:, 60:] == p.vmax).all()                              # every car at vmax, forever
    a = analyse(p, X, V)
    assert not a["jam_end"].any() and (a["onset_s"] == -1).all()
    assert (a["car_seconds_stopped"] == 0).all()


def test_deterministic_for_seed():
    p = Params()
    X1, _ = simulate(p, U(p, 3, seed=5), tap=True)
    X2, _ = simulate(p, U(p, 3, seed=5), tap=True)
    X3, _ = simulate(p, U(p, 3, seed=6), tap=True)
    assert np.array_equal(X1, X2) and not np.array_equal(X1, X3)


def test_tap_stops_tagged_car_for_exactly_tap_s():
    p = Params(p_hesitate=0.0, cars=10)
    X, V = simulate(p, U(p, 2), tap=True, steps=200)
    s, k = p.tap_start_s, p.tap_s
    assert (V[:, s + 1:s + 1 + k, 0] == 0).all()                    # stopped for the tap steps
    assert (V[:, s, 0] == p.vmax).all() and (V[:, s + 1 + k, 0] == 1).all()   # moving before, restarts at 1
    assert (X[:, s, 0] == X[:, s + k, 0]).all()                     # did not move while stopped
    Xn, _ = simulate(p, U(p, 2), tap=False, steps=200)
    assert (Xn[:, s + 1:, 0] != X[:, s + 1:, 0]).any()              # notap tagged car never stops


def test_tap_variant_identical_to_notap_before_the_tap():
    p = Params()
    u = U(p, 3)
    Xt, _ = simulate(p, u, tap=True)
    Xn, _ = simulate(p, u, tap=False)
    assert np.array_equal(Xt[:, :p.tap_start_s + 1], Xn[:, :p.tap_start_s + 1])


def test_steady_car_never_hesitates_and_keeps_gap():
    p = Params()
    X, V = simulate(p, U(p, 4), steady=True)
    c = p.cars // 2
    gap = (np.roll(X, -1, axis=2) - X - 1) % p.n_cells
    # moving cars among the steady car's steps: after each move the gap it leaves ahead is >= 1 cell
    # relative to the leader's position at the start of the step
    assert (V[:, 1:, c] <= np.maximum(gap[:, :-1, c] - 1, 0)).all()


def block_front(x):
    """Front cell of the compact (gap-0) block that contains the rearmost car."""
    xs = np.sort(x)
    k = 0
    while k + 1 < len(xs) and xs[k + 1] == xs[k] + 1:
        k += 1
    return xs[k]


def test_jam_front_speed_p0_is_one_cell_per_step_through_the_full_pipeline():
    # p = 0: the front stopped car leaves, the next follows at once, so the front retreats exactly
    # 1 cell/step = 27 km/h (cell 7.5 m / step 1 s). Hand-built: 25 stopped cars on a 400-cell ring,
    # then the *same* estimator used in run.py (head pattern -> lagged correlation) must return 1.0.
    p = Params(p_hesitate=0.0, n_cells=400, cars=25)
    x0 = (np.arange(25) + 100)[None, :]
    X, V = simulate(p, np.zeros((1, 22, 25), dtype=np.float32), n_cars=25, x0=x0, v0=np.zeros((1, 25), int), steps=22)
    fronts = [X[0, t][V[0, t] == 0].max() for t in range(1, 21)]
    assert np.polyfit(np.arange(1, 21), fronts, 1)[0] == pytest.approx(-1.0, abs=1e-9)
    Xs, Vs = X[:, 1:], V[:, 1:]
    stopped = Vs == 0
    H = head_pattern(jam_members(stopped, 2), stopped, Xs, p.n_cells)
    shift, _ = front_shift(H[:, :20], lag=5, window=20)
    assert shift[0] == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("p_h", [0.3, 0.5])
def test_compact_block_erodes_at_one_minus_p_cells_per_step(p_h):
    # Derivation: in a compact block (cars bumper to bumper, v = 0) the foremost car restarts with
    # probability 1-p each step, and the car behind it is exposed at once, so the block front retreats at
    # (1-p) cells per step on average, for any vmax. Hand-built, 200 replicates, measured over 40 steps.
    p = Params(p_hesitate=p_h, n_cells=3000, cars=100)
    R = 200
    x0 = np.tile(np.arange(100) + 1500, (R, 1))
    Uh = np.stack([draw_uniforms(3, 1, i, 60, 100) for i in range(R)])
    X, V = simulate(p, Uh, n_cars=100, x0=x0, v0=np.zeros((R, 100), int), steps=60)
    f20 = np.mean([block_front(X[b, 20]) for b in range(R)])
    f60 = np.mean([block_front(X[b, 60]) for b in range(R)])
    assert (f20 - f60) / 40 == pytest.approx(1 - p_h, abs=0.03)


def test_front_estimator_recovers_known_speed():
    # synthetic head pattern moving backwards 0.7 cell/step on a 150-cell ring -> estimator says 0.7
    N, T = 150, 600
    H = np.zeros((1, T, N), dtype=np.float32)
    for t in range(T):
        H[0, t, int(round(100 - 0.7 * t)) % N] = 1
    s, peak = front_shift(H, 20, 300)
    assert s[0] == pytest.approx(0.7, abs=0.03) and peak[0] > 0


def test_jam_members_circular():
    st = np.array([[True, True, False, False, False, True, True]])    # wraps: 5,6,0,1 -> 4 stopped
    assert jam_members(st, 4).tolist() == [[True, True, False, False, False, True, True]]
    assert not jam_members(st, 5).any()
