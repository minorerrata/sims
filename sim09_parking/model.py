"""One row of parking spaces leading to a door. numpy only, CPU, fixed seed. See README.md.

Space 1 is next to the door; cars enter from the far end and cannot see past parked cars. Arrivals are
Poisson, `rho` per mean stay; stays have mean 1 (exponential unless said), so with exponential stays the
number parked settles at Poisson(rho), as in Krapivsky & Redner, arXiv:1904.06612.
`runs` independent car parks are advanced side by side, each from empty.
"""
import zlib

import numpy as np

SEED = 10_000
RUNS = 10_000


def last_car(occ):
    """Furthest occupied space (1-based); 0 when the row is empty."""
    S = occ.shape[1]
    return np.where(occ.any(1), S - np.argmax(occ[:, ::-1], 1), 0)


def first_seen(occ):
    """Rule A, 'first space seen' (the paper's meek): stop just behind the last parked car."""
    return last_car(occ) + 1


def first_gap(occ):
    """Rule B, 'first gap' (the paper's prudent): drive in past the last car, take the first gap, at its
    door end. No gap: reach the door, turn, park behind the last car. Returns (space, had_to_turn)."""
    S = occ.shape[1]
    idx = np.arange(1, S + 1)
    L = last_car(occ)
    inside = ~occ & (idx <= L[:, None])
    has = inside.any(1)
    hi = np.where(has, S - np.argmax(inside[:, ::-1], 1), 0)      # first empty space met
    below = occ & (idx < hi[:, None])
    near = np.where(below.any(1), S - np.argmax(below[:, ::-1], 1), 0) + 1
    return np.where(has, near, L + 1), ~has


def door_first(occ):
    """Rule C, 'door first' (the paper's optimistic): go to the door, turn, take the nearest empty space."""
    return np.argmin(occ, 1) + 1


def draw_stay(rng, n, kind):
    if kind == "exp":
        return rng.exponential(1.0, n)
    if kind == "lognormal":                                       # mean 1, sd 0.5
        s = np.sqrt(np.log(1.25))
        return rng.lognormal(-s * s / 2, s, n)
    if kind == "fixed":                                           # all stays within 10% of the mean
        return rng.uniform(0.9, 1.1, n)
    raise ValueError(kind)


def simulate(rho, door_share=0.0, stays=10.0, stay="exp", runs=RUNS, seed=SEED, log=False):
    """Return occupancy (runs x spaces) found by one more arrival, you, after `stays` mean stays of trading.

    Each other driver is a door-first driver with probability `door_share`, else a first-gap driver."""
    key = zlib.crc32(f"{rho}|{door_share}|{stays}|{stay}|{runs}".encode())
    rng = np.random.default_rng([seed, key])
    S = int(rho + 14 * np.sqrt(rho) + 20)
    free_at = np.zeros((runs, S), np.float32)
    t = np.zeros(runs, np.float32)
    rows = np.arange(runs)
    hist = []
    for _ in range(int(stays * rho)):
        t += rng.exponential(1 / rho, runs).astype(np.float32)
        occ = free_at > t[:, None]
        if door_share >= 1:
            k = door_first(occ)
        else:
            k = first_gap(occ)[0]
            if door_share > 0:
                k = np.where(rng.random(runs) < door_share, door_first(occ), k)
        assert k.max() <= S, "row too short"
        d = t + draw_stay(rng, runs, stay).astype(np.float32)
        free_at[rows, k - 1] = d
        if log:
            hist.append((t.copy(), k.astype(np.int16), d))
    t += rng.exponential(1 / rho, runs).astype(np.float32)        # you arrive
    occ = free_at > t[:, None]
    return (occ, t, hist) if log else occ


def trip_seconds(k, turned, width, v_drive, v_walk, entrance, back=False):
    """Entrance -> space k -> door on foot. `turned`: drove to the door first, then back out to k.
    back=True adds the walk back to the car and the drive out."""
    drive = np.where(turned, entrance + k, entrance - k) * width / v_drive
    walk = k * width / v_walk
    if back:
        return drive + 2 * walk + (entrance - k) * width / v_drive
    return drive + walk
