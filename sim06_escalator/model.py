"""Escalator model: stand right / walk left (policy A) against stand on both sides (policy B).

Two lanes (0 = left, 1 = right) on one up escalator. People arrive in order at the foot. Each person has a type
(walker or stander); under B walkers stand (except the share who do not comply). Lane as a pipeline:
    entry   e_i = max(a_i, e_{i-1} + h_i)             h_i = space_i / (v + u_i)   (own space, own speed at entry)
    exit    x_i = max(e_i + T_i, x_{i-1} + d_i)       d_i = space_i / min(vex_i, vex_{i-1})
A faster walker stuck behind a slower person is held to the leader's pace by the exit rule. d_i equals the standard
1.2 m / (v + u) when the leader is not slower, and uses the slower speed otherwise (a stander's 0.8 m space is
used for standers, otherwise the exit rule would cap a standing lane below the 0.5-occupancy headway).
The loop runs over people (n of a few hundred) and is vectorised over runs with numpy.

Common random numbers: ``draws`` depends only on (seed, kind, size, chunk), and every array is drawn independently of
the parameters, so A and B (and every w, rise, ...) see the same arrivals, types, speeds, coins.
"""

from __future__ import annotations

import math

import numpy as np

CHUNK = 1000

# Defaults. Source column: E-rows are the sources listed in this folder's README.
DEFAULTS = {
    "rise": 24.0,         # m, Holborn escalators 4-7 (E3); length L = 2 x rise at 30 degrees (E5, E11)
    "v": 0.72,            # m/s, E5 (43.2 m/min); E3 uses 0.75
    "step": 0.4,          # m, step depth, E3, E5, E9 (fixed)
    "q_s": 0.5,           # stander occupancy: one per two steps, E5 (assumed there); space = 0.4/q_s = 0.8 m
    "q_w": 1 / 3,         # walker occupancy: 3 steps per walker, E5, E3, Fruin (E5); space 1.2 m
    "u_mean": 0.6,        # m/s walker speed relative to steps, E5 (assumed there); E3 uses 0.5. No measured value
    "u_sd": 0.15,         # m/s, assumption; lognormal, clipped to 0.2-1.2 m/s
    "w": 0.40,            # share willing to walk, E3 (assumed 40 %), E7 (read off a chart)
    "jitter_cv": 0.0,     # stander headway jitter, lognormal CV, never below nominal. assumption; baseline 0
    "p_fatigue": 0.0,     # share of walkers who stop part-way, uniform stop point. assumption
    "leak": 0.0,          # share of standers who take the left lane under A when it is free earlier. assumption
    "compliance": 1.0,    # share of walkers who stand under B. assumption (E2: compliance needed staff)
}
U_LO, U_HI = 0.2, 1.2


def L_of(rise: float) -> float:
    return 2.0 * rise


def draws(seed: int, kind: str, size: float, n: int, runs: int, chunk: int) -> dict:
    """Arrays of shape (n, runs). kind 'crowd' (arrival t = 0) or 'stream' (Poisson, size = people a minute, window 600 s;
    people beyond the window are inactive: n must be large enough, checked)."""
    code = {"crowd": 1, "stream": 2}[kind]
    rng = np.random.default_rng([seed, code, int(size * 1000), chunk])
    D = {}
    if kind == "crowd":
        D["arr"] = np.zeros((n, runs))
    else:
        D["arr"] = np.cumsum(rng.exponential(60.0 / size, (n, runs)), axis=0)
        if not (D["arr"][-1] > STREAM_WINDOW).all():
            raise ValueError("n too small for the stream window")
        D["act"] = D["arr"] <= STREAM_WINDOW
    D["u_type"] = rng.random((n, runs))
    D["z_speed"] = rng.standard_normal((n, runs))     # speed = lognormal (mean/sd set at use, see speeds())
    D["u_fat"] = rng.random((n, runs))
    D["u_stop"] = rng.random((n, runs))
    D["u_leak"] = rng.random((n, runs))
    D["u_comp"] = rng.random((n, runs))
    D["z_jit"] = rng.standard_normal((n, runs))
    return D


STREAM_WINDOW = 600.0


def stream_n(lam: float) -> int:
    mean = lam * STREAM_WINDOW / 60.0
    return int(mean + 8 * math.sqrt(mean) + 10)


def speeds(z: np.ndarray, mean: float, sd: float) -> np.ndarray:
    s2 = math.log(1 + (sd / mean) ** 2)
    return np.clip(mean * np.exp(math.sqrt(s2) * z - s2 / 2), U_LO, U_HI)


def simulate(policy: str, D: dict, P: dict, u: np.ndarray | None = None) -> dict:
    """policy 'A' or 'B'. Returns arrays (n, runs): entry, exit, lane, walking (bool: person actually walks), wtype, act."""
    p = {**DEFAULTS, **P}
    arr = D["arr"]; n, R = arr.shape
    act = D["act"] if "act" in D else np.ones(arr.shape, bool)
    v = p["v"]; L = L_of(p["rise"])
    wtype = D["u_type"] < p["w"]
    wk = wtype if policy == "A" else wtype & (D["u_comp"] >= p["compliance"])
    uspd = speeds(D["z_speed"], p["u_mean"], p["u_sd"]) if u is None else u
    uu = np.where(wk, uspd, 0.0)
    fat = wk & (D["u_fat"] < p["p_fatigue"])
    s = np.where(wk, p["step"] / p["q_w"], p["step"] / p["q_s"])
    h = s / (v + uu)
    if p["jitter_cv"] > 0:
        s2 = math.log(1 + p["jitter_cv"] ** 2)
        m = np.maximum(1.0, np.exp(math.sqrt(s2) * D["z_jit"] - s2 / 2))
        h = np.where(wk, h, h * m)
    sf = D["u_stop"]
    T = np.where(fat, sf * L / (v + uu) + (1 - sf) * L / v, L / (v + uu))
    vex = np.where(fat, v, v + uu)
    leak = (~wk) & (D["u_leak"] < p["leak"])
    E = np.full((2, R), -np.inf); X = np.full((2, R), -np.inf); VX = np.full((2, R), np.inf)
    ent = np.full((n, R), np.nan); ext = np.full((n, R), np.nan); lane = np.zeros((n, R), np.int8)
    for i in range(n):
        a = arr[i]
        e0 = np.maximum(a, E[0] + h[i]); e1 = np.maximum(a, E[1] + h[i])
        if policy == "A":
            ln = np.where(wk[i], 0, np.where(leak[i] & (e0 < e1), 0, 1))
        else:
            ln = (e1 < e0).astype(np.int64)
        left = ln == 0
        e = np.where(left, e0, e1)
        d = s[i] / np.minimum(vex[i], np.where(left, VX[0], VX[1]))
        x = np.maximum(e + T[i], np.where(left, X[0], X[1]) + d)
        for l in (0, 1):
            msk = act[i] & (ln == l)
            E[l] = np.where(msk, e, E[l]); X[l] = np.where(msk, x, X[l]); VX[l] = np.where(msk, vex[i], VX[l])
        ent[i] = np.where(act[i], e, np.nan); ext[i] = np.where(act[i], x, np.nan); lane[i] = ln
    return {"entry": ent, "exit": ext, "lane": lane, "walking": wk, "wtype": wtype, "act": act, "arr": arr}


def pipeline_exit(a: np.ndarray, h: np.ndarray, T: np.ndarray, d: np.ndarray):
    """Closed form of one lane (see README): e = H + cummax(a - H), x = D + cummax(e + T - D), H, D running sums of h, d
    (the first person's h and d are taken as 0). Used to cross-check the loop."""
    H = np.cumsum(np.r_[0.0, h[1:]]); Dd = np.cumsum(np.r_[0.0, d[1:]])
    e = H + np.maximum.accumulate(a - H)
    x = Dd + np.maximum.accumulate(e + T - Dd)
    return e, x


def metrics(S: dict) -> dict:
    """Per-run scalars (arrays of length runs)."""
    arr, x, act, wt = S["arr"], S["exit"], S["act"], S["wtype"]
    tot = x - arr
    nact = act.sum(0)
    clear = np.nanmax(x, 0); first = np.nanmin(x, 0)
    out = {"n": nact.astype(float), "clear_s": clear,
           "pph": (nact - 1) / np.maximum(clear - first, 1e-9) * 3600.0,
           "served_ph": (np.nan_to_num(x, nan=1e18) <= STREAM_WINDOW).sum(0) * 3600.0 / STREAM_WINDOW,
           "t_all": np.nanmean(tot, 0)}
    with np.errstate(invalid="ignore"):
        for name, msk in (("t_walker", wt & act), ("t_stander", ~wt & act)):
            cnt = msk.sum(0)
            out[name] = np.where(cnt > 0, np.where(msk, tot, 0).sum(0) / np.maximum(cnt, 1), np.nan)
        out["walker_share"] = (wt & act).sum(0) / np.maximum(nact, 1)
    return out
