"""Episode 3: phantom traffic jam. 10,000 runs per variant plus a density sweep.

Writes ``results.json`` (the single source of every number) and ``timespace_run1.npz``
(run 1 of each variant, for the picture builder). Re-running with the same seed reproduces both.

    uv run python sim02_phantom_jam/run.py [--runs 10000] [--sweep-runs 1000] [--stage sweep|main|all]

The full run is split in two stages so that each stays well under 10 minutes:
``--stage sweep`` (density sweep + sensitivity, writes sweep.json) and ``--stage main``
(reads sweep.json, runs the variants, writes results.json). ``all`` does both.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim02_phantom_jam.model import Params, analyse, draw_uniforms, simulate  # noqa: E402

SEED = 10_000
HERE = pathlib.Path(__file__).resolve().parent
WIDTH = 60                     # random draws per run per step; wide enough for every car count used
SALT_MAIN, SALT_SWEEP, SALT_SENS, SALT_FREE = 0, 1, 2, 3
CHUNK = 250
SWEEP_CARS = list(range(6, 42, 2)) + [45, 50]
SPARSE_RULE_MAX_SHARE = 0.05   # pre-registered: smallest car removal whose tap share-jammed-at-10 <= 5%
KEYS = ["jam_end", "jam_end_n3", "jam_end_n6", "onset_s", "car_seconds_stopped", "tag_distance_cells",
        "tag_d122", "cars_stopped_after_tap", "jam_born_after_tap", "jam_before_tap", "front_kmh", "front_peak"]


def run_variants(p: Params, variants: dict, runs: int, salt: int, keep_run1=False, chunk=CHUNK) -> tuple[dict, dict]:
    """variants: name -> dict(n=cars, tap=bool, steady=bool). Same U for every variant of a run."""
    raw = {k: {m: [] for m in KEYS} for k in variants}
    run1 = {}
    for c0 in range(0, runs, chunk):
        idx = range(c0, min(runs, c0 + chunk))
        U = np.stack([draw_uniforms(SEED, salt, i, p.duration_s, WIDTH) for i in idx])
        for name, v in variants.items():
            X, V = simulate(p, U, n_cars=v["n"], tap=v["tap"], steady=v["steady"])
            a = analyse(p, X, V)
            a["tag_d122"] = a["tag_dist_at"][p.tap_start_s + p.tap_s + 60]
            for m in KEYS:
                raw[name][m].append(a[m])
            if keep_run1 and c0 == 0:
                run1[name] = (X[0].copy(), V[0].copy())
    return {k: {m: np.concatenate(x) for m, x in d.items()} for k, d in raw.items()}, run1


def free_flow(p: Params, runs=2000) -> dict:
    """A lone car on the ring (hesitates, never meets anyone): the free-flow reference."""
    U = np.stack([draw_uniforms(SEED, SALT_FREE, i, p.duration_s, WIDTH) for i in range(runs)])
    X, V = simulate(p, U, n_cars=1)
    d = V.astype(np.int64)[:, 1:, 0]
    s122 = p.tap_start_s + p.tap_s + 60
    return {"cells_per_s": float(d.sum(1).mean() / p.duration_s), "d600": float(d.sum(1).mean()),
            "d122": float(d[:, :s122].sum(1).mean())}


def q(x, qs=(5, 50, 95)):
    return [round(float(v), 2) for v in np.percentile(x, qs)] if len(x) else None


def summarise(p: Params, r: dict, free: dict, notap: dict | None = None) -> dict:
    n = r["jam_end"].size
    j = r["jam_end"]
    ok = j & (r["front_peak"] > 0)
    f = r["front_kmh"][ok]
    ever = r["onset_s"] > 0
    onset = r["onset_s"][ever] / 60
    v_free = free["cells_per_s"]
    delay = (free["d600"] - r["tag_distance_cells"]) / v_free
    delay122 = (free["d122"] - r["tag_d122"]) / v_free
    out = {
        "runs": int(n),
        "share_jam_at_10": round(float(j.mean()), 4),
        "share_jam_at_10_se": round(float(np.sqrt(j.mean() * (1 - j.mean()) / n)), 4),
        "share_jam_at_10_n3": round(float(r["jam_end_n3"].mean()), 4),
        "share_jam_at_10_n6": round(float(r["jam_end_n6"].mean()), 4),
        "share_jam_before_tap": round(float(r["jam_before_tap"].mean()), 4),
        "share_jam_born_after_tap_window": round(float(r["jam_born_after_tap"].mean()), 4),
        "share_ever_jam": round(float(ever.mean()), 4),
        "median_onset_min": round(float(np.median(onset)), 3) if onset.size else None,
        "onset_min_p05_p95": q(onset, (5, 95)),
        "front_speed_runs": int(ok.sum()),
        "front_speed_mean_kmh": round(float(f.mean()), 2) if f.size else None,
        "front_speed_p05_kmh": q(f)[0] if f.size else None,
        "front_speed_median_kmh": q(f)[1] if f.size else None,
        "front_speed_p95_kmh": q(f)[2] if f.size else None,
        "share_behind": round(float((f > 1).mean()), 4) if f.size else None,
        "share_at": round(float((np.abs(f) <= 1).mean()), 4) if f.size else None,
        "share_ahead": round(float((f < -1).mean()), 4) if f.size else None,
        "car_seconds_stopped_mean": round(float(r["car_seconds_stopped"].mean()), 1),
        "car_seconds_stopped_p05_p95": q(r["car_seconds_stopped"], (5, 95)),
        "cars_stopped_after_tap_mean": round(float(r["cars_stopped_after_tap"].mean()), 2),
        "tagged_delay_s_mean": round(float(delay.mean()), 2),
        "tagged_delay_s_median": round(float(np.median(delay)), 2),
        "tagged_delay_s_p05_p95": q(delay, (5, 95)),
        "tagged_delay_122s_mean": round(float(delay122.mean()), 2),
    }
    if notap is not None:
        dn = (free["d600"] - notap["tag_distance_cells"]) / v_free
        dn122 = (free["d122"] - notap["tag_d122"]) / v_free
        extra = delay - dn
        extra122 = delay122 - dn122
        out["tagged_extra_delay_s_mean"] = round(float(extra.mean()), 2)          # paired with notap, 10 min
        out["tagged_extra_delay_122s_mean"] = round(float(extra122.mean()), 2)    # paired, 60 s after the tap
        out["tagged_extra_delay_122s_median"] = round(float(np.median(extra122)), 2)
        pre = ~r["jam_before_tap"]
        out["share_jam_born_given_no_pre_jam"] = round(float(r["jam_born_after_tap"][pre].mean()), 4) if pre.any() else None
        pre_n = ~notap["jam_before_tap"]
        out["share_jam_born_given_no_pre_jam_notap"] = round(float(notap["jam_born_after_tap"][pre_n].mean()), 4) if pre_n.any() else None
        out["share_jam_at_10_notap_paired"] = round(float(notap["jam_end"].mean()), 4)
        out["share_jam_at_10_both"] = round(float((j & notap["jam_end"]).mean()), 4)
        out["share_jam_at_10_tap_only"] = round(float((j & ~notap["jam_end"]).mean()), 4)
        out["share_jam_at_10_notap_only"] = round(float((~j & notap["jam_end"]).mean()), 4)
    return out


def histogram(r: dict, lo=0, hi=30, w=1.0) -> dict:
    ok = r["jam_end"] & (r["front_peak"] > 0)
    edges = np.arange(lo, hi + w, w)
    return {"bin_edges_kmh": edges.tolist(), "counts": np.histogram(np.clip(r["front_kmh"][ok], lo, hi - 1e-9), edges)[0].tolist()}


def sweep_stage(p: Params, sweep_runs: int) -> dict:
    pts = []
    for n in SWEEP_CARS:
        raw, _ = run_variants(p, {"tap": dict(n=n, tap=True, steady=False), "notap": dict(n=n, tap=False, steady=False)},
                              sweep_runs, SALT_SWEEP)
        row = {"cars": n, "density_per_cell": round(n / p.n_cells, 4),
               "density_per_km": round(n / (p.n_cells * p.cell_m / 1000), 1)}
        for k in ("tap", "notap"):
            row[f"{k}_share_jam_at_10"] = round(float(raw[k]["jam_end"].mean()), 4)
            row[f"{k}_share_jam_before_tap"] = round(float(raw[k]["jam_before_tap"].mean()), 4)
            row[f"{k}_share_jam_born_after_tap"] = round(float(raw[k]["jam_born_after_tap"].mean()), 4)
        pts.append(row)
        print(n, row["tap_share_jam_at_10"], row["notap_share_jam_at_10"], row["notap_share_jam_before_tap"], flush=True)
    sens = []
    for ph in (0.1, 0.2, 0.5):
        ps = Params(**{**p.__dict__, "p_hesitate": ph})
        raw, _ = run_variants(ps, {"tap": dict(n=p.cars, tap=True, steady=False), "notap": dict(n=p.cars, tap=False, steady=False)},
                              sweep_runs, SALT_SENS)
        row = {"p_hesitate": ph}
        for k in ("tap", "notap"):
            ok = raw[k]["jam_end"] & (raw[k]["front_peak"] > 0)
            row[f"{k}_share_jam_at_10"] = round(float(raw[k]["jam_end"].mean()), 4)
            row[f"{k}_front_mean_kmh"] = round(float(raw[k]["front_kmh"][ok].mean()), 2) if ok.any() else None
        row["notap_share_jam_before_tap"] = round(float(raw["notap"]["jam_before_tap"].mean()), 4)
        sens.append(row)
        print("p", ph, row, flush=True)
    # pre-registered sparse rule: fewest removed cars (largest n <= base) with tap share-jammed <= 5%
    base = p.cars
    cand = [r for r in pts if r["cars"] <= base and r["tap_share_jam_at_10"] <= SPARSE_RULE_MAX_SHARE]
    sparse_n = max(r["cars"] for r in cand) if cand else None
    return {"runs_per_point": sweep_runs, "points": pts, "sensitivity_p": sens,
            "sparse_rule": f"fewest cars removed from {base} such that tap share jammed at minute 10 <= {SPARSE_RULE_MAX_SHARE:.0%} "
                           f"in the sweep (grid of car counts)", "sparse_cars": sparse_n}


def main_stage(p: Params, runs: int, sweep: dict) -> dict:
    sparse_n = sweep["sparse_cars"] or max(2, p.cars // 2)
    variants = {
        "tap": dict(n=p.cars, tap=True, steady=False),
        "notap": dict(n=p.cars, tap=False, steady=False),
        "sparse": dict(n=sparse_n, tap=True, steady=False),
        "sparse_notap": dict(n=sparse_n, tap=False, steady=False),
        "steady1": dict(n=p.cars, tap=True, steady=True),
    }
    t0 = time.time()
    free = free_flow(p)
    raw, run1 = run_variants(p, variants, runs, SALT_MAIN, keep_run1=True)
    # Cost of the tap to the tagged car on an empty road with no hesitation: exact, from the rules.
    p0 = Params(**{**p.__dict__, "p_hesitate": 0.0})
    z = np.zeros((1, p.duration_s, WIDTH), dtype=np.float32)
    Xt, _ = simulate(p0, z, n_cars=6, tap=True)
    Xn, _ = simulate(p0, z, n_cars=6, tap=False)
    lost_cells = int(((Xn[0, -1, 0] - Xt[0, -1, 0]) % p.n_cells))
    res = {"free_flow": {**free, "kmh": round(free["cells_per_s"] * p.cell_m / p.step_s * 3.6, 1),
                         "tap_cost_empty_road_s": lost_cells / p.vmax}}
    for k in variants:
        res[k] = summarise(p, raw[k], free, notap=raw["notap"] if k in ("tap", "steady1") else None)
        res[k]["cars"] = variants[k]["n"]
    res["sparse"]["share_jam_at_10_notap_same_cars"] = round(float(raw["sparse_notap"]["jam_end"].mean()), 4)
    res["front_speed_hist_tap"] = histogram(raw["tap"])
    res["front_speed_hist_notap"] = histogram(raw["notap"])
    res["steady1_vs_tap"] = {
        "share_jam_diff": round(res["steady1"]["share_jam_at_10"] - res["tap"]["share_jam_at_10"], 4),
        "car_seconds_ratio": round(res["steady1"]["car_seconds_stopped_mean"] / res["tap"]["car_seconds_stopped_mean"], 3),
        "se_diff": round(float(np.sqrt(res["steady1"]["share_jam_at_10_se"] ** 2 + res["tap"]["share_jam_at_10_se"] ** 2)), 4),
    }
    np.savez_compressed(HERE / "timespace_run1.npz", **{f"{k}_{a}": arr for k, (X, V) in run1.items()
                        for a, arr in (("x", X), ("v", V))})
    res["main_elapsed_s"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10_000)
    ap.add_argument("--sweep-runs", type=int, default=1_000)
    ap.add_argument("--stage", choices=["sweep", "main", "all"], default="all")
    args = ap.parse_args()
    p = Params()
    t0 = time.time()
    if args.stage in ("sweep", "all"):
        sw = sweep_stage(p, args.sweep_runs)
        sw["elapsed_s"] = round(time.time() - t0, 1)
        (HERE / "sweep.json").write_text(json.dumps(sw, indent=1) + "\n")
        print(f"sweep stage {sw['elapsed_s']} s; sparse cars = {sw['sparse_cars']}")
    if args.stage in ("main", "all"):
        sw = json.loads((HERE / "sweep.json").read_text())
        res = main_stage(p, args.runs, sw)
        results = {
            "seed": SEED, "runs": args.runs,
            "params": {**{k: v for k, v in p.__dict__.items()}, "cars": p.cars, "vmax_kmh": round(p.vmax_kmh, 1),
                       "density_per_km": round(p.density_per_km, 1), "ring_m": p.ring_m,
                       "sparse_cars": sw["sparse_cars"],
                       "sparse_removed": round(1 - sw["sparse_cars"] / p.cars, 4)},
            "sweep": sw, **res,
        }
        results["wall_s"] = {"sweep": sw["elapsed_s"], "main": res["main_elapsed_s"]}
        (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        print(json.dumps({k: results[k] for k in ("tap", "notap", "sparse", "steady1")}, indent=1))
        print("main stage", res["main_elapsed_s"], "s")


if __name__ == "__main__":
    main()
