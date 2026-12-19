"""Nagel-Schreckenberg ring road, vectorised over many runs at once.

Rules (all cars in parallel, each step; checked on 12 Dec 2026 against the Wikipedia page
"Nagel-Schreckenberg model"):
  1. accelerate: v <- min(v + 1, vmax)
  2. slow to the gap: v <- min(v, gap)            (gap = empty cells to the car ahead)
  3. hesitate: with probability p, a moving car does v <- v - 1
  4. move: x <- x + v                              (on a ring)
Conventional scale: 1 cell = 7.5 m, 1 step = 1 s, vmax = 5 cells/step = 135 km/h.

Cars never overtake, so car i's leader is always car i+1 (mod n).
Common random numbers: ``U[b, t, i]`` is the hesitation draw of car i at step t in run b.
Every variant of a run uses the same U, so variants differ only by the intervention.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Params:
    cell_m: float = 7.5
    step_s: float = 1.0
    vmax: int = 5                 # cells per step
    p_hesitate: float = 0.3
    n_cells: int = 150            # ring length: 150 cells = 1,125 m
    cars: int = 30                # density 0.20 cars per cell = 26.7 cars/km
    duration_s: int = 600         # ten minutes
    tap_start_s: int = 60         # "minute 1"
    tap_s: int = 2
    warmup_s: int = 30            # jam detection ignores the start-up transient
    jam_min_cars: int = 4         # >= this many consecutive stopped cars = a jam
    steady_cap_gap: int = 1       # steady driver: v <= gap - 1, and never hesitates

    @property
    def vmax_kmh(self) -> float:
        return self.vmax * self.cell_m / self.step_s * 3.6

    @property
    def density_per_km(self) -> float:
        return self.cars / (self.n_cells * self.cell_m / 1000)

    @property
    def ring_m(self) -> float:
        return self.n_cells * self.cell_m


def initial_positions(n_cells: int, n: int) -> np.ndarray:
    """n cars evenly spread (as evenly as integers allow) around the ring, car 0 at cell 0."""
    return (np.arange(n) * n_cells) // n


def draw_uniforms(seed: int, salt: int, run_index: int, steps: int, width: int) -> np.ndarray:
    """Per-run hesitation draws, independent of how runs are chunked."""
    ss = np.random.SeedSequence([seed, salt, run_index])
    return np.random.Generator(np.random.PCG64(ss)).random((steps, width), dtype=np.float32)


def step_once(x, v, p: Params, u, hesitate_off=None, cap_cols=None, force_stop_col=None):
    """One parallel update. x, v: int arrays [B, n]; u: [B, n] draws. Returns new (x, v)."""
    nxt = np.roll(x, -1, axis=1)
    gap = (nxt - x - 1) % p.n_cells
    v = np.minimum(v + 1, p.vmax)
    v = np.minimum(v, gap)
    if cap_cols is not None:
        for c in cap_cols:
            v[:, c] = np.minimum(v[:, c], np.maximum(gap[:, c] - p.steady_cap_gap, 0))
    hes = (u < p.p_hesitate) & (v > 0)
    if hesitate_off is not None:
        for c in hesitate_off:
            hes[:, c] = False
    v = v - hes
    if force_stop_col is not None:
        v[:, force_stop_col] = 0
    return (x + v) % p.n_cells, v


def simulate(p: Params, U: np.ndarray, n_cars: int | None = None, tap: bool = False,
             steady: bool = False, steps: int | None = None, x0=None, v0=None):
    """Run B runs at once. U: [B, T, >=n]. Returns X [B,T+1,n] (int16) and V [B,T+1,n] (int8).

    tap: car 0 is forced to v = 0 for ``tap_s`` steps starting at step ``tap_start_s``.
    steady: car n//2 never hesitates and keeps v <= gap - 1.
    """
    n = n_cars if n_cars is not None else p.cars
    B, T = U.shape[0], (steps if steps is not None else U.shape[1])
    x = np.tile(initial_positions(p.n_cells, n), (B, 1)) if x0 is None else np.array(x0)
    v = np.zeros((B, n), dtype=np.int64) if v0 is None else np.array(v0)
    X = np.empty((B, T + 1, n), dtype=np.int16)
    V = np.empty((B, T + 1, n), dtype=np.int8)
    X[:, 0], V[:, 0] = x, v
    s_col = [n // 2] if steady else None
    for t in range(T):
        stop = 0 if (tap and p.tap_start_s <= t < p.tap_start_s + p.tap_s) else None
        x, v = step_once(x, v, p, U[:, t, :n], hesitate_off=s_col, cap_cols=s_col, force_stop_col=stop)
        X[:, t + 1], V[:, t + 1] = x, v
    return X, V


# ---------------------------------------------------------------- measures

def jam_members(stopped: np.ndarray, n_min: int) -> np.ndarray:
    """stopped: bool [..., n_cars]. True for cars in a run of >= n_min consecutive stopped cars (circular)."""
    win = stopped.copy()
    for k in range(1, n_min):
        win &= np.roll(stopped, -k, axis=-1)
    member = win.copy()
    for k in range(1, n_min):
        member |= np.roll(win, k, axis=-1)
    return member


def head_pattern(member, stopped, X, n_cells):
    """Float32 [B, T, n_cells]: 1 at the cell of each jam head (jam car whose leader is moving)."""
    head = member & ~np.roll(stopped, -1, axis=-1)
    H = np.zeros(head.shape[:2] + (n_cells,), dtype=np.float32)
    b, t, i = np.nonzero(head)
    H[b, t, X[b, t, i]] = 1.0
    return H


def front_shift(H: np.ndarray, lag: int, window: int):
    """Backward shift of the jam-head pattern, cells per step, from the last ``window`` frames.

    c[k] = sum over frame pairs (t, t+lag) and cells x of H[t+lag, x] * H[t, x+k]; the peak k is how far
    (in cells) the pattern moved backwards in ``lag`` steps. Parabolic interpolation around the peak.
    Returns (cells_per_step [B], peak height [B]).
    """
    T = H.shape[1]
    t0 = max(0, T - window)
    a, b = H[:, t0 + lag:], H[:, t0:T - lag]
    C = (np.conj(np.fft.rfft(a, axis=2)) * np.fft.rfft(b, axis=2)).sum(axis=1)
    c = np.fft.irfft(C, n=H.shape[2], axis=1)
    N = c.shape[1]
    k = c.argmax(axis=1)
    idx = np.arange(c.shape[0])
    ym, y0, yp = c[idx, (k - 1) % N], c[idx, k], c[idx, (k + 1) % N]
    den = ym - 2 * y0 + yp
    off = np.where(np.abs(den) > 1e-9, 0.5 * (ym - yp) / np.where(den == 0, 1, den), 0.0)
    kk = np.where(k > N // 2, k - N, k) + np.clip(off, -0.5, 0.5)
    return kk / lag, y0


def analyse(p: Params, X: np.ndarray, V: np.ndarray, n_list=(3, 4, 6), lag: int = 20, window: int = 300) -> dict:
    """Per-run measures from the recorded time-space arrays (steps 1..T; step 0 is the start)."""
    B, T1, n = X.shape
    T = T1 - 1
    Xs, Vs = X[:, 1:], V[:, 1:]
    stopped = Vs == 0
    out = {}
    member = jam_members(stopped, p.jam_min_cars)
    anyjam = member.any(axis=2)
    anyjam_w = anyjam.copy()
    anyjam_w[:, :p.warmup_s] = False
    out["jam_end"] = anyjam[:, -1]
    for m in n_list:
        out[f"jam_end_n{m}"] = jam_members(stopped[:, -1], m).any(axis=1)
    ever = anyjam_w.any(axis=1)
    onset = np.where(ever, anyjam_w.argmax(axis=1) + 1, -1)          # step number (1-based)
    out["onset_s"] = onset
    out["car_seconds_stopped"] = stopped[:, p.warmup_s:].sum(axis=(1, 2))
    out["tag_distance_cells"] = Vs[:, :, 0].astype(np.int64).sum(axis=1)
    out["tag_dist_at"] = {s: Vs[:, :s, 0].astype(np.int64).sum(axis=1) for s in
                          (p.tap_start_s + p.tap_s + 60, T)}
    out["cars_stopped_after_tap"] = stopped[:, p.tap_start_s:].any(axis=1).sum(axis=1)
    # Was a jam born at the tap? No jam in the 30..tap_start window, one within 60 s after the tap ends.
    pre = anyjam_w[:, :p.tap_start_s].any(axis=1)
    post = anyjam_w[:, p.tap_start_s:p.tap_start_s + p.tap_s + 60].any(axis=1)
    out["jam_born_after_tap"] = ~pre & post
    out["jam_before_tap"] = pre
    H = head_pattern(member, stopped, Xs, p.n_cells)
    shift, peak = front_shift(H, lag, window)
    out["front_kmh"] = shift * p.cell_m / p.step_s * 3.6
    out["front_peak"] = peak
    return out
