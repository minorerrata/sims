"""Optimal stopping ("the 37 % rule") as flat hunting: vectorised numpy, deterministic per (seed, n, run index).

Every parameter is ASSUMED. n flats are viewed one at a time in uniformly random order. A flat has a
quality score (i.i.d. uniform(0,1), used only by the full-information rule); the flat ranks are 1 = best ... n = worst.
You see only how a flat compares with the ones already seen (its relative rank), must decide on the spot and cannot
go back. Policies:

  cutoff_r     pass on the first r flats, then take the first flat better than all seen so far; if none, you are
               stuck with the LAST flat ("stuck" = no flat qualified).
  rank_rule    Chow-Moriguti-Robbins-Samuels: backward induction on the relative rank, minimises the expected rank.
  full_info    scores known to be uniform(0,1): take a best-so-far flat whose score clears a threshold that depends on
               the number of flats still to come (Gilbert-Mosteller), by backward induction on a grid.
Variants: availability (a flat the rule would take is still there only with probability p, a flat's coin ``V`` is
fixed per run so every r and every p sees the same coins) and an unknown number of flats (Poisson arrivals over a
time window, time-based cut-off).

Common random numbers: ``draws(seed, n, runs, start)`` gives run i the same flats, order and availability coins in
every policy and variant; the draw depends only on (seed, n, run index).
"""

from __future__ import annotations

import math

import numpy as np

M_POISSON = 200          # flat slots drawn per run for the Poisson world (a window of 1 with rate <= 50 never fills them)
GRID = 20001             # grid points for the full-information backward induction


def draws(seed: int, n: int, runs: int, start: int = 0):
    """(S, V): scores and availability coins, shape (runs, n), uniform(0,1); run ``start + i`` is row i."""
    S = np.empty((runs, n)); V = np.empty((runs, n))
    for i in range(runs):
        u = np.random.default_rng([seed, 1, n, start + i]).random(2 * n)
        S[i] = u[:n]; V[i] = u[n:]
    return S, V


def ranks_from_scores(S):
    """Rank of every flat among all n, 1 = best (scores are continuous, so no ties)."""
    n = S.shape[1]
    return n - np.argsort(np.argsort(S, axis=1), axis=1)


def best_so_far(S):
    """True where the flat is better than every flat seen before it (the first flat always is)."""
    return S == np.maximum.accumulate(S, axis=1)


def rel_ranks(S):
    """Relative rank among the flats seen so far (1 = best so far); shape (runs, n)."""
    runs, n = S.shape
    Y = np.ones((runs, n), dtype=np.int64)
    for j in range(1, n):
        Y[:, j] = 1 + (S[:, :j] > S[:, j:j + 1]).sum(axis=1)
    return Y


def cutoff_all(real):
    """Policy cutoff_r for every r = 0..n-1 at once. ``real[i, j]``: flat j (0-based) would be taken by the rule.

    Returns (pick, stuck), both (runs, n) with column r = cut-off r: pick = first qualifying flat at index >= r, or
    the last flat if none qualifies (stuck)."""
    runs, n = real.shape
    idx = np.where(real, np.arange(n), n)
    nxt = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    stuck = nxt == n
    return np.where(stuck, n - 1, nxt), stuck


def first_true(real):
    """First qualifying flat per run (cut-off 0 form) and the stuck flag (none qualified: last flat)."""
    pick, stuck = cutoff_all(real)
    return pick[:, 0], stuck[:, 0]


def take(R, pick):
    """Rank of the flat picked. pick is (runs,) or (runs, k)."""
    if pick.ndim == 1:
        return R[np.arange(R.shape[0]), pick]
    return np.take_along_axis(R, pick, axis=1)


def top10_limit(n: int) -> int:
    return max(1, math.ceil(0.1 * n))


def outcome(rank, pick, stuck, n: int) -> dict:
    return {"rank": rank, "pick": pick, "stuck": stuck, "best": rank == 1, "top3": rank <= 3,
            "top10": rank <= top10_limit(n), "views": pick + 1}


# ---------------------------------------------------------------- rank-minimising rule (Chow et al. 1964)
def rank_rule(n: int):
    """Backward induction for the expected final rank. Returns (thr, expected_rank): accept flat k (1-based) iff its
    relative rank y <= thr[k-1]; thr[n-1] = n (the last flat is forced). expected_rank = optimal E[rank].

    E[final rank | relative rank y at time k] = y (n+1)/(k+1). W[k] = expected cost of optimal play from flat k on,
    before y_k is seen: W[n] = (n+1)/2, W[k] = mean over y=1..k of min(y (n+1)/(k+1), W[k+1])."""
    W = np.zeros(n + 2)
    W[n + 1] = np.inf
    W[n] = (n + 1) / 2
    for k in range(n - 1, 0, -1):
        y = np.arange(1, k + 1)
        W[k] = np.minimum(y * (n + 1) / (k + 1), W[k + 1]).mean()
    thr = np.zeros(n, dtype=np.int64)
    for k in range(1, n):
        thr[k - 1] = int(math.floor(W[k + 1] * (k + 1) / (n + 1) + 1e-12))
    thr[n - 1] = n
    return thr, float(W[1])


def rank_rule_pick(Y, thr):
    """(pick, reached_last): reached_last = no flat before the last was accepted."""
    ok = Y <= thr[None, :]
    ok[:, -1] = True
    return first_true(ok)


# ---------------------------------------------------------------- full information (Gilbert and Mosteller 1966)
def fullinfo_thresholds(n: int, grid: int = GRID):
    """Returns (d, value): d[m] = threshold for a best-so-far flat with m flats still to come (d[0] = 0);
    value = P(win) of the optimal rule for n flats. h_m(x) = best win probability with m flats to come and current
    maximum x:  h_m(x) = x h_{m-1}(x) + int_x^1 max(y^{m-1}, h_{m-1}(y)) dy, h_0 = 0."""
    x = np.linspace(0.0, 1.0, grid); dx = x[1] - x[0]
    h = np.zeros(grid)
    d = np.zeros(n)
    for m in range(1, n + 1):
        stop = x ** (m - 1)
        if m - 1 >= 1:
            cross = np.nonzero(stop >= h)[0]
            i = int(cross[0])
            if i == 0:
                d[m - 1] = 0.0
            else:
                a, b = stop[i - 1] - h[i - 1], stop[i] - h[i]
                d[m - 1] = x[i - 1] + dx * (-a) / (b - a)
        g = np.maximum(stop, h)
        seg = (g[1:] + g[:-1]) / 2 * dx
        tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
        h = x * h + tail
    return d, float(h[0])


def fullinfo_pick(S, B, d):
    n = S.shape[1]
    thr = d[(n - 1) - np.arange(n)]
    return first_true(B & (S >= thr[None, :]))


# ---------------------------------------------------------------- exact formulas
def exact_p_best(n: int, r: int) -> float:
    """P(best | cutoff r, n): (r/n) sum_{i=r+1}^{n} 1/(i-1) for r >= 1, 1/n for r = 0."""
    if r == 0:
        return 1.0 / n
    return (r / n) * sum(1.0 / (i - 1) for i in range(r + 1, n + 1))


def exact_stuck(n: int, r: int) -> float:
    """P(no flat qualifies) = P(the best flat is among the first r) = r/n."""
    return r / n


def exact_p_best_avail(n: int, r: int, p: float) -> float:
    """P(best | cutoff r, n) when a flat the rule would take is available only with probability p (the last flat is
    taken when reached). Position i (1-based) is a best-so-far flat with probability 1/i independently of the others;
    the best flat k wins if it is available and no earlier best-so-far flat after r was taken."""
    total, prod = 0.0, 1.0
    for k in range(r + 1, n):
        total += prod * p / n
        prod *= 1.0 - p / k
    return total + prod / n


def best_r(values) -> int:
    return int(np.argmax(values))


# ---------------------------------------------------------------- unknown number of flats (Poisson arrivals)
def poisson_draws(seed: int, runs: int, start: int = 0, m: int = M_POISSON):
    """(E, S): unit exponential gaps and scores, shape (runs, m). Rate and window are applied later, so every rate
    sees the same flats in the same order, only squeezed in time."""
    E = np.empty((runs, m)); S = np.empty((runs, m))
    for i in range(runs):
        g = np.random.default_rng([seed, 2, start + i])
        E[i] = g.standard_exponential(m); S[i] = g.random(m)
    return E, S


def poisson_world(E, S, lam: float, window: float = 1.0) -> dict:
    """Arrival times lam-rate over [0, window]; N flats per run; rank among the N (1 = best); best-so-far flags."""
    m = E.shape[1]
    times = np.cumsum(E, axis=1) / lam
    valid = times <= window
    N = valid.sum(axis=1)
    if N.max() >= m:
        raise ValueError("Poisson slots exhausted")
    Sm = np.where(valid, S, -1.0)
    B = valid & (Sm == np.maximum.accumulate(Sm, axis=1))
    R = m - np.argsort(np.argsort(Sm, axis=1), axis=1)
    return {"times": times, "valid": valid, "N": N, "B": B, "R": R}


def poisson_pick(w: dict, real):
    """First qualifying flat; none -> last flat that arrived (stuck); no flat at all -> pick -1, rank 0."""
    N = w["N"]; runs = real.shape[0]
    has = real.any(axis=1)
    first = np.argmax(real, axis=1)
    pick = np.where(has, first, N - 1)
    stuck = ~has
    rank = np.where(N > 0, w["R"][np.arange(runs), np.maximum(pick, 0)], 0)
    return pick, stuck, rank


def poisson_time_rule(w: dict, c: float):
    """Look without choosing until time c (fraction of the window), then take the first best-so-far flat."""
    return poisson_pick(w, w["B"] & (w["times"] >= c))


def poisson_count_rule(w: dict, r):
    """Pass on the first r flats (r scalar or per run), then take the first best-so-far flat."""
    idx = np.arange(w["B"].shape[1])[None, :]
    r = np.asarray(r).reshape(-1, 1) if np.ndim(r) else r
    return poisson_pick(w, w["B"] & (idx >= r))


def poisson_outcome(w: dict, rank, pick, stuck) -> dict:
    N = w["N"]; ok = N > 0
    lim = np.maximum(1, np.ceil(0.1 * N))
    return {"rank": rank, "pick": pick, "stuck": stuck, "best": ok & (rank == 1), "top3": ok & (rank <= 3) & (rank >= 1),
            "top10": ok & (rank >= 1) & (rank <= lim), "views": np.where(ok, pick + 1, 0), "no_flat": ~ok}
