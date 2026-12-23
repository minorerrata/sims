"""pytest checks: hand-worked rows, and the exact densities in arXiv:1904.06612 (door-first crowd)."""
import numpy as np

from sim09_parking import model as M


def row(s):
    return np.array([[c == "x" for c in s]])


def test_rules_by_hand():
    r = row("_x__xx_x__")                         # door on the left; last car at 8
    assert M.first_seen(r)[0] == 9
    assert [int(v[0]) for v in M.first_gap(r)] == [7, 0]
    assert M.door_first(r)[0] == 1
    assert M.first_gap(row("xx__xx__"))[0][0] == 3  # door end of the gap
    full = row("xxx__")
    assert [int(v[0]) for v in M.first_gap(full)] == [4, 1] and M.door_first(full)[0] == 4
    empty = row("____")
    assert M.first_gap(empty)[0][0] == M.door_first(empty)[0] == M.first_seen(empty)[0] == 1


def test_exact_densities_door_first():
    """Paper eqs (8), (12), (16a) and rho3 = lam(rho12 - rho123), at lam = 4."""
    lam = 4.0
    occ = M.simulate(4, 1.0, stays=20, runs=40_000)
    r1 = lam / (1 + lam)
    # solve (11a),(11b): 0 = lam r1 - r2 - lam r12 ; 0 = lam(r1 + r2) - 2(1+lam) r12
    A = np.array([[-1, -lam], [lam, -2 * (1 + lam)]])
    r2, r12 = np.linalg.solve(A, [-lam * r1, -lam * r1])
    r123 = lam**3 / (lam**3 + 3 * lam**2 + 6 * lam + 6)
    r3 = lam * (r12 - r123)
    for got, want in zip(occ[:, :3].mean(0), (r1, r2, r3)):
        assert abs(got - want) < 4.5 * np.sqrt(want * (1 - want) / 40_000)


def test_trip_times():
    k = np.array([10])
    a = M.trip_seconds(k, np.array([False]), 2.5, 2.5, 1.25, 100)[0]
    b = M.trip_seconds(k, np.array([True]), 2.5, 2.5, 1.25, 100)[0]
    assert a == 90 + 20 and b == 110 + 20


def test_repeatable():
    assert (M.simulate(20, runs=200) == M.simulate(20, runs=200)).all()
