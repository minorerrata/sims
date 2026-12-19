"""Plane boarding: a discrete-time aisle model, vectorised over runs.

Every parameter below was fixed before the first run and is NOT tuned to the papers.

Cabin: one door at the front, one aisle, ``rows`` rows of ``seats_per_row`` seats (ABC | DEF). The aisle is a line
of ``rows`` cells, one per row; cell 0 is the row next to the door. One tick = one second.

Passengers (queue order = order of entry):
  * enter cell 0 when it is free (at most one per tick; ``door_gap_s`` ticks apart at least, 1 by default);
  * each tick, walk forward one cell if the next cell is free (1 s per row: a seat pitch of about 0.8 m at a queue
    walking pace of about 0.8 m/s; [S2] states the same one second to walk past each row, as its own assumption
    (rows 32 in apart, "if one assumes that it takes roughly one second to walk past each row"); [S1] does not). Passengers are updated front-most first, so a queue
    moves as a train: a follower may step into the cell its leader left in the same tick;
  * on reaching their row, stow a bag for ``stow`` ticks: gamma(shape 2) with mean ``mean_stow_s`` (5 s, [S2]'s
    estimate), rounded to whole seconds. Shape 2 = a stow is rarely instant and has a tail of slow ones; ASSUMED;
  * then the seat shuffle: ``shuffle_s`` ticks (5 s, ASSUMED: stand up, step out, step back, for each seated
    passenger who sits between the aisle and the target seat). The aisle cell stays occupied the whole time;
  * sit down. The aisle cell is freed in that tick.

Board time = tick after which the last passenger is seated (a lone passenger for row r with no bag needs r + 1 s:
one tick to step into cell 0, then r steps).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

POLICIES = ("random", "blocks", "back_to_front", "front_to_back", "wilma", "steffen")
# added for the audit runs; NOT in POLICIES, so every loop over POLICIES (results.json, runs_main.npz) is unchanged
EXTRA_POLICIES = ("back_to_front_ordered",)

# phase codes (internal)
WAIT, WALK, BUSY, SEATED = 0, 1, 2, 3
# state codes (traces): 0 not yet in the aisle, 1 walking/queueing, 2 stowing, 3 shuffling, 4 seated
TRACE_STATES = ("not_entered", "walking", "stowing", "shuffling", "seated")


@dataclass(frozen=True)
class Params:
    rows: int = 12
    seats_per_row: int = 6
    mean_stow_s: float = 5.0
    stow_shape: float = 2.0
    shuffle_s: int = 5
    swap_share: float = 0.10
    tick_s: float = 1.0
    # added for the audit runs; each default reproduces the earlier model exactly
    door_gap_s: int = 1               # fewest ticks between two entrants at the door (1 = as fast as cell 0 frees up)
    stow_dist: str = "gamma"          # "gamma" (shape 2) or "weibull" (shape ``weibull_shape``, field data [SZ1])
    weibull_shape: float = 1.7
    bag_share: float = 1.0            # share of passengers who stow a bag (the rest stow 0 s)

    @property
    def n(self) -> int:
        return self.rows * self.seats_per_row

    @property
    def block_rows(self) -> int:
        assert self.rows % 3 == 0
        return self.rows // 3

    def with_(self, **kw) -> "Params":
        return dataclasses.replace(self, **kw)


def seat_ids(p: Params):
    ids = np.arange(p.n)
    return ids // p.seats_per_row, ids % p.seats_per_row     # row, col of each passenger id (= seat)


def stage_of_col(p: Params, col):
    """0 window, 1 middle, 2 aisle (cols 0..2 are the left side, 3..5 the right)."""
    half = p.seats_per_row // 2
    d = np.where(col < half, col, p.seats_per_row - 1 - col)   # distance from the window on its own side
    return np.where(d == 0, 0, np.where(d == half - 1, 2, 1))


def groups(p: Params, policy: str):
    """Integer boarding group of each seat id (lower boards first); ties are broken by the random key."""
    row, col = seat_ids(p)
    back = p.rows - 1 - row                                    # 0 = rearmost row
    if policy == "random":
        return np.zeros(p.n)
    if policy == "blocks":
        return (back // p.block_rows).astype(float)
    if policy == "back_to_front":
        return back.astype(float)
    if policy == "back_to_front_ordered":
        # [S2]'s back-to-front: back row first; inside a row window, then middle, then aisle (the left/right pair is random)
        return (back * 3 + stage_of_col(p, col)).astype(float)
    if policy == "front_to_back":
        return row.astype(float)
    if policy == "wilma":
        return stage_of_col(p, col).astype(float)
    if policy == "steffen":
        # stage (window, middle, aisle) > alternate-row wave (back row, then every second row; then the skipped rows)
        # > side (left, then right) > row from the back. Unique per seat, so no random key is needed.
        side = (col >= p.seats_per_row // 2).astype(int)
        wave = back % 2
        return (((stage_of_col(p, col) * 2 + wave) * 2 + side) * p.rows + back).astype(float)
    raise ValueError(policy)


def build_queue(p: Params, policy: str, u, sw=None, swap_share: float = 0.0):
    """Queue (entry order) of seat ids, shape [R, N]. ``u`` [R, N] uniform keys break ties inside a group.
    ``sw`` [R, N] uniform keys pick which passengers are swapped (exactly round(swap_share * N) of them)."""
    key = groups(p, policy)[None, :] + u * 0.999
    order = np.argsort(key, axis=1, kind="stable")
    if swap_share > 0:
        k = int(round(swap_share * p.n))
        if k >= 2:
            rot = np.argsort(sw, axis=1)[:, :k]                       # k random queue positions, random order
            rr = np.arange(order.shape[0])[:, None]
            moved = order[rr, rot]                                    # passengers at those positions
            new = order.copy()
            new[rr, rot] = np.roll(moved, -1, axis=1)                 # each takes the next one's place: a k-cycle
            order = new
    return order


def blocker_mask(p: Params):
    """[seats_per_row, seats_per_row] bool: mask[c, s] is True if a seated passenger in seat s blocks seat c."""
    half = p.seats_per_row // 2
    m = np.zeros((p.seats_per_row, p.seats_per_row), bool)
    for c in range(p.seats_per_row):
        if c < half:
            m[c, c + 1:half] = True
        else:
            m[c, half:c] = True
    return m


def simulate(p: Params, row, col, stow, trace: bool = False):
    """Board R cabins at once. ``row``, ``col``, ``stow`` are [R, N] in QUEUE order (position 0 enters first);
    ``stow`` is whole seconds. Returns a dict (board time in seconds, stowing counts, per-passenger seat times)."""
    R, N = row.shape
    ridx = np.arange(R)
    bmask = blocker_mask(p)
    phase = np.zeros((R, N), np.int8)
    pos = np.zeros((R, N), np.int16)
    stow_left = stow.astype(np.int32).copy()
    shuf_left = np.zeros((R, N), np.int32)
    occ = np.zeros((R, p.rows), bool)
    seated = np.zeros((R, p.rows, p.seats_per_row), bool)
    done = np.zeros((R, N), np.int32)
    nseat = np.zeros(N, np.int64)                    # runs in which queue position k is seated
    maxst = np.zeros(R, np.int32)
    sumst = np.zeros(R, np.int64)
    enter_t = np.full((R, N), -1, np.int32)
    tr_pos, tr_state, tr_cnt = [], [], []
    first, frontier, t = 0, 0, 0

    def seat(k, m):
        r = ridx[m]
        phase[m, k] = SEATED
        occ[r, pos[m, k]] = False
        seated[r, row[m, k], col[m, k]] = True
        done[m, k] = t + 1
        nseat[k] += int(m.sum())

    def arrive(k, m):
        r = ridx[m]
        blockers = (seated[r, row[m, k]] & bmask[col[m, k]]).sum(axis=1)
        shuf_left[m, k] = blockers * p.shuffle_s
        none = m & (stow_left[:, k] + shuf_left[:, k] == 0)
        phase[m, k] = BUSY
        if none.any():
            seat(k, none)

    while first < N:
        cnt = np.zeros(R, np.int32)
        k = first - 1
        while True:
            k += 1                                   # frontier grows as people enter, so test it afresh each time
            if k >= N or k > frontier:
                break
            if nseat[k] == R:
                continue
            ph = phase[:, k].copy()
            m = ph == BUSY
            if m.any():
                st = m & (stow_left[:, k] > 0)
                cnt += st
                stow_left[st, k] -= 1
                sh = m & ~st
                shuf_left[sh, k] -= 1
                fin = m & (stow_left[:, k] == 0) & (shuf_left[:, k] == 0)
                if fin.any():
                    seat(k, fin)
            m = ph == WALK
            if m.any():
                nxt = np.minimum(pos[:, k] + 1, p.rows - 1)
                mv = m & ~occ[ridx, nxt]
                if mv.any():
                    r = ridx[mv]
                    occ[r, pos[mv, k]] = False
                    pos[mv, k] += 1
                    occ[r, pos[mv, k]] = True
                    ar = mv & (pos[:, k] == row[:, k])
                    if ar.any():
                        arrive(k, ar)
            if k == 0:
                can = (ph == WAIT) & ~occ[:, 0]
            else:
                can = (ph == WAIT) & (phase[:, k - 1] != WAIT) & ~occ[:, 0]
                if p.door_gap_s > 1:
                    can &= (t - enter_t[:, k - 1]) >= p.door_gap_s
            if can.any():
                phase[can, k] = WALK
                pos[can, k] = 0
                occ[can, 0] = True
                enter_t[can, k] = t
                frontier = max(frontier, k + 1)
                ar = can & (row[:, k] == 0)
                if ar.any():
                    arrive(k, ar)
        maxst = np.maximum(maxst, cnt)
        sumst += cnt
        if trace:
            st = np.where(phase == WAIT, 0, np.where(phase == WALK, 1, np.where(phase == SEATED, 4,
                          np.where(stow_left > 0, 2, 3)))).astype(np.int8)
            tr_pos.append(pos.copy()); tr_state.append(st); tr_cnt.append(cnt.copy())
        t += 1
        while first < N and nseat[first] == R:
            first += 1
        if t > 100_000:
            raise RuntimeError("boarding did not finish")
    board = done.max(axis=1) * p.tick_s
    out = {"board_s": board.astype(float), "max_stowing": maxst, "sum_stowing": sumst,
           "avg_stowing": sumst / done.max(axis=1), "seat_tick": done, "enter_tick": enter_t, "ticks": t}
    if trace:
        out["trace_pos"] = np.stack(tr_pos)       # [T, R, N] aisle cell (queue order)
        out["trace_state"] = np.stack(tr_state)   # [T, R, N]
        out["trace_stowing"] = np.stack(tr_cnt)   # [T, R]
    return out


def draw(seed: int, salt: int, index: int, n: int):
    """Per-run draws for run ``index``: tie keys u, unit-mean gamma stow draws g, swap keys sw. Same for every policy."""
    rng = np.random.default_rng([seed, salt, index])
    return rng.random(n), rng.gamma(2.0, 0.5, n), rng.random(n)


def draw_extra(seed: int, salt: int, index: int, n: int):
    """Extra per-run draws (a separate stream, so ``draw`` is untouched): bag keys and Weibull keys, uniform [0, 1)."""
    rng = np.random.default_rng([seed, salt, index, 1])
    return rng.random(n), rng.random(n)


def stow_ticks(p: Params, g, wu=None):
    """Gamma(shape 2) draws g (mean 1, from ``draw``) -> whole-second stow times with mean ``mean_stow_s``.
    With ``stow_dist == "weibull"`` the uniform keys ``wu`` (from ``draw_extra``) give Weibull(``weibull_shape``) times."""
    if p.stow_dist == "weibull":
        scale = p.mean_stow_s / math.gamma(1 + 1 / p.weibull_shape)
        return np.rint(scale * (-np.log1p(-wu)) ** (1 / p.weibull_shape)).astype(np.int32)
    if p.stow_dist != "gamma":
        raise ValueError(p.stow_dist)
    if p.stow_shape != 2.0:
        raise ValueError("draw() fixes the gamma shape at 2; change it there")
    return np.rint(g * p.mean_stow_s).astype(np.int32)


def board(p: Params, policy: str, u, g, sw, swap_share: float = 0.0, trace: bool = False, extra=None):
    """Full pipeline for a batch: queue from policy, then simulate. Passenger i = seat i holds stow draw g[i].
    ``extra`` = (bag_u, weibull_u) from ``draw_extra``, needed only for ``bag_share < 1`` or ``stow_dist == "weibull"``."""
    row_s, col_s = seat_ids(p)
    order = build_queue(p, policy, u, sw, swap_share)
    st = stow_ticks(p, g, None if extra is None else extra[1])
    if p.bag_share < 1.0:
        st = np.where(extra[0] < p.bag_share, st, 0).astype(np.int32)
    stow = np.take_along_axis(st, order, axis=1)
    res = simulate(p, row_s[order], col_s[order], stow, trace=trace)
    res["order"] = order
    return res
