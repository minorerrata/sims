"""Escalator: stand right / walk left (A) against stand on both sides (B). 10,000 runs in the headline cells, seed 10,000.

    uv run python -I sim06_escalator/run.py [--runs 10000] [--sweep-runs 1000] [--out DIR] [--quick]

Writes ``results.json`` (single source of every number) into --out (default: this folder). Sign convention: every
"diff" is A minus B, so a positive time difference means standing on both sides (B) is faster/better.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim06_escalator import model as M  # noqa: E402

SEED = 10_000
HERE = pathlib.Path(__file__).resolve().parent
KEYS = ("clear_s", "pph", "served_ph", "t_all", "t_walker", "t_stander", "walker_share", "n")
RISES = (5, 10, 18, 24, 30)
FAT_AT_24 = 0.10                      # fatigue mode "scaled": share stopping = 0.10 x rise / 24 (assumption)
W_GRID = [round(0.10 + 0.025 * i, 3) for i in range(33)]


def w_e7(rise: float) -> float:
    """Share walking tied to rise: 0.65 at 5 m falling linearly to 0.40 at 24 m, held at 0.40 beyond (E7, read off a chart)."""
    return round(float(np.clip(0.65 - 0.25 * (rise - 5) / 19, 0.40, 0.65)), 4)


def summ(x: np.ndarray) -> dict:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"mean": None}
    return {"mean": float(x.mean()), "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
            "se": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0}


def run_cell(kind: str, size: float, P: dict, runs: int) -> dict:
    n = int(size) if kind == "crowd" else M.stream_n(size)
    acc = {"A": {k: [] for k in KEYS}, "B": {k: [] for k in KEYS}}
    for c in range((runs + M.CHUNK - 1) // M.CHUNK):
        r = min(M.CHUNK, runs - c * M.CHUNK)
        D = M.draws(SEED, kind, size, n, r, c)
        for pol in "AB":
            m = M.metrics(M.simulate(pol, D, P))
            for k in KEYS:
                acc[pol][k].append(m[k])
    cat = {pol: {k: np.concatenate(v) for k, v in acc[pol].items()} for pol in acc}
    out = {"kind": kind, "size": size, "runs": runs, "P": {k: P.get(k, M.DEFAULTS[k]) for k in M.DEFAULTS}}
    for pol in "AB":
        out[pol] = {k: summ(cat[pol][k]) for k in KEYS}
    out["diff_A_minus_B"] = {k: summ(cat["A"][k] - cat["B"][k]) for k in KEYS if k not in ("walker_share", "n")}
    out["share_B_faster_clear"] = float((cat["B"]["clear_s"] < cat["A"]["clear_s"]).mean())
    out["share_B_faster_t_all"] = float((cat["B"]["t_all"] < cat["A"]["t_all"]).mean())
    ok = ~np.isnan(cat["A"]["t_walker"])
    out["share_walkers_faster_under_A"] = float((cat["A"]["t_walker"][ok] < cat["B"]["t_walker"][ok]).mean())
    ok = ~np.isnan(cat["A"]["t_stander"])
    out["share_standers_faster_under_A"] = float((cat["A"]["t_stander"][ok] < cat["B"]["t_stander"][ok]).mean())
    out["clear_ratio_B_over_A"] = out["B"]["clear_s"]["mean"] / out["A"]["clear_s"]["mean"] if kind == "crowd" else None
    return out


def crossings(ws, d):
    """w where d (A minus B clear time; positive = B faster) changes sign, by linear interpolation."""
    lo = hi = None
    for i in range(len(ws) - 1):
        if d[i] > 0 >= d[i + 1] and lo is None:
            lo = ws[i] + (ws[i + 1] - ws[i]) * d[i] / (d[i] - d[i + 1])
        if d[i] <= 0 < d[i + 1]:
            hi = ws[i] + (ws[i + 1] - ws[i]) * (-d[i]) / (d[i + 1] - d[i])
    return {"w_lo": None if lo is None else round(lo, 4), "w_hi": None if hi is None else round(hi, 4)}


def compact(c: dict) -> dict:
    keep = {"runs": c["runs"], "diff_clear_s": c["diff_A_minus_B"]["clear_s"]["mean"], "diff_t_all": c["diff_A_minus_B"]["t_all"]["mean"],
            "clear_A": c["A"]["clear_s"]["mean"], "clear_B": c["B"]["clear_s"]["mean"],
            "pph_A": c["A"]["pph"]["mean"], "pph_B": c["B"]["pph"]["mean"],
            "t_all_A": c["A"]["t_all"]["mean"], "t_all_B": c["B"]["t_all"]["mean"],
            "t_walker_A": c["A"]["t_walker"]["mean"], "t_walker_B": c["B"]["t_walker"]["mean"],
            "t_stander_A": c["A"]["t_stander"]["mean"], "t_stander_B": c["B"]["t_stander"]["mean"],
            "served_ph_A": c["A"]["served_ph"]["mean"], "served_ph_B": c["B"]["served_ph"]["mean"],
            "share_B_faster_clear": c["share_B_faster_clear"]}
    return keep


PARAM_TABLE = [
    ("rise_m", 24, "E3, E5, E11; sweep 5, 10, 18, 24, 30; length = 2 x rise (30 degrees)"),
    ("v_mps", 0.72, "E5 (43.2 m/min); E3 uses 0.75; sensitivity 0.5-0.75"),
    ("step_m", 0.4, "E3, E5, E9"),
    ("q_s", 0.5, "E5 (assumed there); E9 cross-check up to 0.7; sensitivity 0.4-0.7. Stander space 0.8 m, headway 1.11 s"),
    ("q_w", 0.3333, "E5, E3, Fruin via E5 (3 steps per walker, space 1.2 m); sensitivity 0.25-0.5"),
    ("u_mean_mps / u_sd_mps", "0.6 / 0.15", "mean E5 (assumed there), E3 uses 0.5, no measured value; sd assumption; lognormal clipped 0.2-1.2; sensitivity mean 0.4-0.9"),
    ("min exit spacing", "space / slower of the two exit speeds", "E5 (1.2 m/(v+u)) generalised to the leader's pace; stander 0.8 m: ours"),
    ("w", 0.40, "E3 (assumed 40 %), E7 (0.40-0.45 read off a chart); sweep 0.10-0.90; coupled to rise: 0.65 at 5 m to 0.40 at 24 m (E7, read off a chart, held at 0.40 beyond)"),
    ("jitter_cv", 0.0, "assumption (CV 0.2 as sensitivity): stander headway x max(1, lognormal mean 1)"),
    ("p_fatigue", 0.0, "assumption, no source. Stop point uniform over the ride, then stands. Scaled mode: 0.10 x rise/24 (assumption)"),
    ("leak", 0.0, "assumption; sensitivity 0-0.3"),
    ("compliance", 1.0, "assumption (E2); sensitivity 0.7-1; non-complying walkers walk in whichever lane frees first"),
    ("arrivals", "crowd N = 200, 500, 1000 at t = 0; stream lambda 30-250 a minute for 600 s", "assumption (E3 full load 225/min); window 600 s ours"),
    ("seed", SEED, "as sim02, sim05; common random numbers across A, B and every parameter"),
    ("runs", "10,000 headline and coupled cells; 1,000 per sweep cell", "design"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10_000)
    ap.add_argument("--sweep-runs", type=int, default=1000)
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--quick", action="store_true", help="smoke test: few runs, coarse grid")
    a = ap.parse_args()
    runs, sr = (40, 20) if a.quick else (a.runs, a.sweep_runs)
    wgrid = W_GRID[::8] if a.quick else W_GRID
    t0 = time.time()
    R = {"seed": SEED, "runs": runs, "sweep_runs": sr, "sign": "diff = A minus B; positive time difference = stand-on-both-sides (B) faster",
         "params": [{"name": n, "value": v, "source": s} for n, v, s in PARAM_TABLE]}
    log = lambda m: print(f"{time.time() - t0:7.1f}s {m}", flush=True)

    # 1. headline
    H = {}
    for N in (200, 500, 1000):
        H[f"crowd_N{N}"] = run_cell("crowd", N, {}, runs); log(f"headline crowd {N}")
    H["low_demand_30pm"] = run_cell("stream", 30, {}, runs); log("headline low demand")
    H["busy_stream_150pm"] = run_cell("stream", 150, {}, runs); log("headline busy stream")
    R["headline"] = H
    # analytic expectation (E5 numbers, saturated, no ride time)
    cs, cw = 60 * 0.72 / 0.4 * 0.5, 60 * (0.72 + 0.6) / 0.4 / 3
    R["analytic"] = {"C_s_per_min": cs, "C_w_per_min": cw, "B_min_per_person": 1 / (2 * cs),
                     "A_min_per_person_w40": max(0.6 / cs, 0.4 / cw), "w_window": [0.5, round(cw / (2 * cs), 4)]}

    # 2. w x rise grid, crowd N = 500, with and without rise-scaled fatigue
    G, X = {}, {}
    for fm, f24 in (("fatigue_none", 0.0), ("fatigue_10pct_scaled", FAT_AT_24)):
        G[fm], X[fm] = {}, {}
        for rise in RISES:
            P = {"rise": rise, "p_fatigue": min(1.0, f24 * rise / 24)}
            rows = []
            for w in wgrid:
                c = run_cell("crowd", 500, {**P, "w": w}, sr)
                rows.append({"w": w, **compact(c)})
            G[fm][f"rise_{rise}"] = rows
            ws = [r["w"] for r in rows]
            X[fm][f"rise_{rise}"] = {"clear_time": crossings(ws, [r["diff_clear_s"] for r in rows]),
                                     "mean_time_all": crossings(ws, [r["diff_t_all"] for r in rows])}
            log(f"grid {fm} rise {rise}")
    R["w_grid"] = G; R["crossover"] = X

    # 3. share walking tied to rise (E7), crowd N = 500 and low-demand stream
    C = {}
    for fm, f24 in (("fatigue_none", 0.0), ("fatigue_10pct_scaled", FAT_AT_24)):
        C[fm] = {}
        for rise in RISES:
            P = {"rise": rise, "w": w_e7(rise), "p_fatigue": min(1.0, f24 * rise / 24)}
            C[fm][f"rise_{rise}"] = {"w": P["w"], "crowd_N500": run_cell("crowd", 500, P, runs),
                                     "low_demand_30pm": run_cell("stream", 30, P, sr)}
            log(f"coupled {fm} {rise}")
    R["w_tied_to_rise"] = C

    # 4. demand sweep at 24 m, and rise sweep at low and busy demand
    S = {}
    for lam in (30, 60, 90, 120, 150, 200, 250):
        for w in (0.2, 0.4, 0.6):
            S[f"lam{lam}_w{w}"] = compact(run_cell("stream", lam, {"w": w}, sr))
        log(f"demand {lam}")
    R["demand_sweep_rise24"] = S
    Rs = {}
    for lam in (30, 150):
        for rise in RISES:
            Rs[f"lam{lam}_rise{rise}"] = compact(run_cell("stream", lam, {"rise": rise}, sr))
    R["rise_sweep_stream_w40"] = Rs
    log("rise sweep")

    # 5. sensitivity (crowd N = 500, rise 24, w 0.40, one parameter at a time)
    V = {"v": (0.5, 0.6, 0.75), "q_s": (0.4, 0.6, 0.7), "q_w": (0.25, 0.4, 0.5), "u_mean": (0.4, 0.5, 0.75, 0.9),
         "jitter_cv": (0.2, 0.4), "p_fatigue": (0.025, 0.05, 0.10), "leak": (0.1, 0.3), "compliance": (0.7, 0.85, 0.95)}
    SN = {"base": compact(run_cell("crowd", 500, {}, sr))}
    for k, vals in V.items():
        for val in vals:
            SN[f"{k}={val}"] = compact(run_cell("crowd", 500, {k: val}, sr))
    R["sensitivity_crowd500_rise24_w40"] = SN
    # walking share windows under the sensitivity values that move the window
    SW = {}
    for name, P in (("base", {}), ("u_mean=0.4", {"u_mean": 0.4}), ("q_s=0.7", {"q_s": 0.7}), ("q_w=0.5", {"q_w": 0.5}),
                    ("p_fatigue=0.10", {"p_fatigue": 0.10}), ("jitter_cv=0.2", {"jitter_cv": 0.2})):
        rows = [{"w": w, **compact(run_cell("crowd", 500, {**P, "w": w}, sr))} for w in wgrid]
        SW[name] = {"crossover": crossings([r["w"] for r in rows], [r["diff_clear_s"] for r in rows]),
                    "diff_clear_s": [r["diff_clear_s"] for r in rows], "w": [r["w"] for r in rows]}
    R["sensitivity_crossover_rise24"] = SW
    log("sensitivity")
    R["timing_s"] = round(time.time() - t0, 1)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(R, indent=1))
    log(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
