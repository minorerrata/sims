"""Episode 4 (Run It 10,000 Times): bus bunching. 10,000 runs per policy, seed 10,000.

Writes ``results.json`` (the single source of every number), ``runs_main.npz`` (per-run metrics for every policy,
so every paired figure can be recomputed) and ``sens.json`` (1,000 runs per sensitivity setting).

    uv run python sim04_bus_bunching/run.py [--runs 10000] [--sens-runs 1000]
                                                         [--stage main|sens|assemble|all]

Common random numbers: run index i uses the same arrival gaps, travel-noise and alighting draws in every policy and
every variant (draws depend only on seed, i and the stop count).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim04_bus_bunching.model import POLICIES, Params, draws, simulate  # noqa: E402

SEED = 10_000
HERE = pathlib.Path(__file__).resolve().parent
CHUNK = 1000
CASES = ("none", "schedule_hold", "headway_hold", "extra_bus")    # extra_bus = none with one more bus
SRC = {"none": "none", "schedule_hold": "schedule_hold", "headway_hold": "headway_hold", "extra_bus": "none"}


def case_params(p: Params, case: str) -> Params:
    """extra_bus: one more bus on the same route; the yardstick H stays the scheduled headway of the base fleet."""
    if case == "extra_bus":
        return p.with_(buses=p.buses + 1, headway_ref_s=p.sched_h_s)
    return p


def metrics(p: Params, o: dict) -> dict:
    H = p.h_ref_s
    nb = np.maximum(o["meas_board"], 1)
    hn = np.maximum(o["h_n"], 1)
    hm = o["h_sum"] / hn
    cv = np.sqrt(np.maximum(0.0, o["h_sq"] / hn / np.maximum(hm, 1e-9) ** 2 - 1.0))
    vis = np.maximum(o["visits"], 1); bor = np.maximum(o["boarders"], 1); tp = np.maximum(o["tp_events"], 1)
    wait = o["meas_wsum"] / nb
    ride = o["pass_s"] / bor
    lt = np.maximum(o["long_tot"], 1); at = np.maximum(o["all_tot"], 1)
    m = {
        "mean_wait_s": wait, "wait_over_half_H": wait / (H / 2), "share_wait_gt_H": o["meas_gtH"] / nb,
        "share_wait_gt_2H": o["meas_gt2H"] / nb, "headway_mean_s": hm, "headway_cv": cv,
        "pred_wait_formula_s": o["h_sq"] / np.maximum(2 * o["h_sum"], 1e-9),
        "pred_wait_exact_s": o["g_sq"] / np.maximum(o["g_sum"] + o["stay_sum"], 1e-9),
        "wait_over_half_headway": wait / (hm / 2),
        "bunch_time_share": o["bunch_time_share"], "bunch_bus_share": o["bunch_bus_share"],
        "bunched_visit_share": o["bunched_visits"] / vis, "t_first_bunch_s": o["t_first_bunch_s"],
        "any_bunch_ever": o["any_bunch_ever"].astype(np.float64), "max_gap_ratio": o["max_gap_ratio"],
        "crowd_bus_share": o["crowded_visits"] / vis, "crowd_pax_share": o["board_crowded"] / bor,
        "pax_above_plan": o["board_gt_plan"] / bor, "bus_above_plan": o["visits_gt_plan"] / vis,
        "load_bus": o["load_sum"] / vis, "load_pax": o["board_load"] / bor, "max_load": o["max_load"],
        "loop_time_s": p.n_stops * p.buses * p.meas_s / vis, "ride_s": ride, "trip_s": wait + ride,
        "cap_event_share": o["cap_events"] / vis, "left_behind_share": o["left_behind"] / bor,
        "long_followed2": o["long_f2"] / lt, "long_followed3": o["long_f3"] / lt,
        "all_followed2": o["all_f2"] / at, "all_followed3": o["all_f3"] / at,
        "hold_share_tp": o["holds"] / tp, "mean_hold_s_tp": o["hold_sum"] / tp, "max_hold_s": o["hold_max"],
        "violations": o["viol"], "unboarded_meas": o["unboarded_meas"], "meas_passengers": o["meas_arrived"],
        "visits": o["visits"],
    }
    m["wait_bin_s"] = o["bin_w"] / np.maximum(o["bin_n"], 1)
    m["bunch_bin"] = o["bunch_bin"]
    return {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}


def run_case(p: Params, case: str, runs: int, start: int = 0) -> dict:
    pc = case_params(p, case)
    out = {}
    for a in range(0, runs, CHUNK):
        n = min(CHUNK, runs - a)
        E, Z, U = draws(SEED, pc, n, start + a)
        m = metrics(pc, simulate(pc, SRC[case], E, Z, U))
        for k, v in m.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def save_runs(path, res):
    np.savez_compressed(path, **{f"{c}|{k}": v.astype(np.float32) for c, a in res.items() for k, v in a.items()})


def load_runs(path):
    d = np.load(path)
    res = {}
    for key in d.files:
        c, k = key.rsplit("|", 1)
        res.setdefault(c, {})[k] = d[key].astype(np.float64)
    return res


def summ(x) -> dict:
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"n": 0}
    q = np.percentile(x, [5, 50, 95])
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(q[1]), "p5": float(q[0]), "p95": float(q[2]),
            "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0, "se": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0}


def paired(a, b) -> dict:
    """Run-by-run: share of runs where a is strictly lower than b, ties, mean b - a, SE."""
    d = b - a
    return {"share_a_lower": float((d > 0).mean()), "share_tie": float((d == 0).mean()), "share_b_lower": float((d < 0).mean()),
            "mean_b_minus_a": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(d.size))}


def stage_main(runs: int) -> dict:
    p = Params()
    return {c: run_case(p, c, runs) for c in CASES}


SENS = {"base": {}, "board_1.5": {"board_s": 1.5}, "board_4": {"board_s": 4.0}, "lam_0.3": {"lam_per_min": 0.3},
        "lam_0.7": {"lam_per_min": 0.7}, "cv_0.05": {"cv": 0.05}, "cv_0.25": {"cv": 0.25},
        "fleet_5": {"buses": 5}, "fleet_7": {"buses": 7}, "hold_f_0.85": {"hold_f": 0.85},
        "hold_f_0.90": {"hold_f": 0.90}, "hold_f_1.00": {"hold_f": 1.00}}


def sens_stage(runs: int) -> dict:
    out = {}
    for name, kw in SENS.items():
        p = Params().with_(**kw)
        res = {c: run_case(p, c, runs) for c in CASES}
        w = {c: res[c]["mean_wait_s"] for c in CASES}
        t = {c: res[c]["trip_s"] for c in CASES}
        mean = lambda d: {c: round(float(v.mean()) / 60, 3) for c, v in d.items()}
        out[name] = {
            "params": kw, "H_min": round(p.h_ref_s / 60, 3),
            "mean_wait_min": mean(w), "mean_trip_min": mean(t),
            "wait_over_half_H_none": round(float(res["none"]["wait_over_half_H"].mean()), 3),
            "wait_over_half_H_headway_hold": round(float(res["headway_hold"]["wait_over_half_H"].mean()), 3),
            "headway_cv": {c: round(float(res[c]["headway_cv"].mean()), 3) for c in CASES},
            "any_bunch_ever_none": round(float(res["none"]["any_bunch_ever"].mean()), 4),
            "bunch_time_share_none": round(float(res["none"]["bunch_time_share"].mean()), 4),
            "share_wait_gt_H": {c: round(float(res[c]["share_wait_gt_H"].mean()), 4) for c in CASES},
            "crowd_pax_share_none": round(float(res["none"]["crowd_pax_share"].mean()), 4),
            "crowd_bus_share_none": round(float(res["none"]["crowd_bus_share"].mean()), 4),
            "cap_event_share_none": round(float(res["none"]["cap_event_share"].mean()), 4),
            "loop_time_min": {c: round(float(res[c]["loop_time_s"].mean()) / 60, 2) for c in CASES},
            "order_wait": sorted(CASES, key=lambda c: w[c].mean()),
            "order_trip": sorted(CASES, key=lambda c: t[c].mean()),
            "headway_beats_schedule_wait": round(paired(w["headway_hold"], w["schedule_hold"])["share_a_lower"], 4),
            "holds_beat_none_wait": round(paired(w["headway_hold"], w["none"])["share_a_lower"], 4),
            "holds_beat_none_trip": round(paired(t["headway_hold"], t["none"])["share_a_lower"], 4),
            "extra_vs_headway_wait_min": round(float((w["extra_bus"] - w["headway_hold"]).mean()) / 60, 3),
            "extra_vs_none_wait_min": round(float((w["extra_bus"] - w["none"]).mean()) / 60, 3),
        }
    return {"runs": runs, "results": out}


def assemble(runs: int) -> dict:
    p = Params()
    R = load_runs(HERE / "runs_main.npz")
    scal = [k for k in R["none"] if R["none"][k].ndim == 1]
    r = {"seed": SEED, "runs": runs,
         "params": {"n_stops": p.n_stops, "buses": p.buses, "headway_min": p.headway_s / 60,
                    "sched_loop_min": p.sched_loop_s / 60, "free_loop_min": round(p.free_loop_s / 60, 2),
                    "slack": p.slack, "lam_per_min": p.lam_per_min, "door_s": p.door_s, "board_s": p.board_s,
                    "alight_s": p.alight_s, "alight_p": p.alight_p, "cap": p.cap, "crowd": p.crowd, "cv": p.cv,
                    "sep_s": p.sep_s, "tp_every": p.tp_every, "timepoints": p.n_stops // p.tp_every, "hold_f": p.hold_f,
                    "hold_target_min": round(p.hold_target_s / 60, 2), "hold_cap_s": p.hold_cap_s,
                    "warm_min": p.warm_s / 60, "meas_min": p.meas_s / 60, "drain_min": p.drain_s / 60,
                    "bunch_frac": p.bunch_frac, "bunch_threshold_min": p.bunch_frac * p.h_ref_s / 60,
                    "tau_f_s": p.tau_f, "dwell0_s": p.dwell0_s, "travel_mean_s": p.travel_mean_s,
                    "initial_load": p.initial_load, "even_headway_free_min": round(p.h_free_s / 60, 2),
                    "expected_boarders_per_visit": round(p.lam_per_min * p.h_free_s / 60, 2),
                    "extra_bus_buses": p.buses + 1}}
    r["cases"] = {c: {k: summ(R[c][k]) for k in scal} for c in CASES}
    # time profile (mean over runs): wait by boarding time (30-min bins) and share of snapshots with a bunch
    r["profile"] = {c: {"wait_min_by_half_hour": [round(float(np.nanmean(R[c]["wait_bin_s"][:, j])) / 60, 3)
                                                  for j in range(R[c]["wait_bin_s"].shape[1])],
                        "bunch_share_by_half_hour": [round(float(R[c]["bunch_bin"][:, j].mean()), 4)
                                                     for j in range(R[c]["bunch_bin"].shape[1])]} for c in CASES}
    pw = {}
    for a, b in (("headway_hold", "none"), ("schedule_hold", "none"), ("headway_hold", "schedule_hold"),
                 ("extra_bus", "none"), ("extra_bus", "headway_hold")):
        for met in ("mean_wait_s", "trip_s", "share_wait_gt_H", "loop_time_s"):
            pw[f"{a}_vs_{b}|{met}"] = paired(R[a][met], R[b][met])
    r["paired"] = pw
    N_ = R["none"]
    r["fit"] = {}
    for c in CASES:
        o, pr, ex = R[c]["mean_wait_s"], R[c]["pred_wait_formula_s"], R[c]["pred_wait_exact_s"]
        r["fit"][c] = {"observed_mean_wait_min": float(o.mean()) / 60, "formula_mean_min": float(pr.mean()) / 60,
                       "formula_exact_mean_min": float(ex.mean()) / 60,
                       "ratio_obs_over_formula": float(o.mean() / pr.mean()), "ratio_obs_over_exact": float(o.mean() / ex.mean()),
                       "corr_per_run": float(np.corrcoef(o, pr)[0, 1]),
                       "mean_abs_rel_err": float(np.mean(np.abs(o - pr) / pr)),
                       "naive_half_h_mean_min": float((R[c]["headway_mean_s"] / 2).mean()) / 60}
    # kill criteria numbers
    n_, hh, sh, eb = R["none"], R["headway_hold"], R["schedule_hold"], R["extra_bus"]
    H2 = p.sched_h_s / 2
    r["kill"] = {
        "k1_bunching_appears": {"none_any_bunch_share": float(n_["any_bunch_ever"].mean()),
                                "headway_hold_any_bunch_share": float(hh["any_bunch_ever"].mean()),
                                "schedule_hold_any_bunch_share": float(sh["any_bunch_ever"].mean()),
                                "none_median_t_first_min": float(np.nanmedian(n_["t_first_bunch_s"])) / 60,
                                "none_bunch_time_share": float(n_["bunch_time_share"].mean()),
                                "none_runs_bunched_half_of_window": float((n_["bunch_time_share"] >= 0.5).mean()),
                                "none_bus_share": float(n_["bunch_bus_share"].mean())},
        "k2_wait_over_half_H": {"none": float(n_["wait_over_half_H"].mean()), "headway_hold": float(hh["wait_over_half_H"].mean()),
                                "none_over_even_free_spacing": float(n_["wait_over_half_headway"].mean())},
        "k3_holding": {"wait_cut_headway_pct": float(100 * (1 - hh["mean_wait_s"].mean() / n_["mean_wait_s"].mean())),
                       "wait_cut_schedule_pct": float(100 * (1 - sh["mean_wait_s"].mean() / n_["mean_wait_s"].mean())),
                       "trip_cut_headway_pct": float(100 * (1 - hh["trip_s"].mean() / n_["trip_s"].mean())),
                       "trip_cut_schedule_pct": float(100 * (1 - sh["trip_s"].mean() / n_["trip_s"].mean())),
                       "loop_time_min": {c: float(R[c]["loop_time_s"].mean()) / 60 for c in CASES},
                       "headway_cuts_ride_time": float(hh["ride_s"].mean() - n_["ride_s"].mean())},
        "k4_headway_vs_schedule": {"wait_min": [float(hh["mean_wait_s"].mean()) / 60, float(sh["mean_wait_s"].mean()) / 60],
                                   "trip_min": [float(hh["trip_s"].mean()) / 60, float(sh["trip_s"].mean()) / 60],
                                   "share_gt_H": [float(hh["share_wait_gt_H"].mean()), float(sh["share_wait_gt_H"].mean())]},
        "k5_extra_bus": {"wait_min": {c: float(R[c]["mean_wait_s"].mean()) / 60 for c in CASES},
                         "trip_min": {c: float(R[c]["trip_s"].mean()) / 60 for c in CASES}},
        "k6_crowding": {"bus_share": float(n_["crowd_bus_share"].mean()), "pax_share": float(n_["crowd_pax_share"].mean()),
                        "load_bus": float(n_["load_bus"].mean()), "load_pax": float(n_["load_pax"].mean()),
                        "runs_pax_gt_bus": float((n_["crowd_pax_share"] > n_["crowd_bus_share"]).mean()),
                        "pax_above_plan": float(n_["pax_above_plan"].mean()), "bus_above_plan": float(n_["bus_above_plan"].mean()),
                        "headway_hold_bus_share": float(hh["crowd_bus_share"].mean()),
                        "headway_hold_pax_share": float(hh["crowd_pax_share"].mean())},
        "threes": {c: {"long_followed2": float(R[c]["long_followed2"].mean()), "long_followed3": float(R[c]["long_followed3"].mean()),
                       "all_followed2": float(R[c]["all_followed2"].mean()), "all_followed3": float(R[c]["all_followed3"].mean())}
                   for c in CASES}}
    sens = HERE / "sens.json"
    if sens.exists():
        r["sensitivity"] = json.loads(sens.read_text())
    tm = HERE / "timing.json"
    if tm.exists():
        r["runtime_s"] = json.loads(tm.read_text())
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10_000)
    ap.add_argument("--sens-runs", type=int, default=1000)
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    stages = ["main", "sens", "assemble"] if a.stage == "all" else [a.stage]
    tm_path = HERE / "timing.json"
    timing = json.loads(tm_path.read_text()) if tm_path.exists() else {}
    for st in stages:
        t0 = time.time()
        if st == "main":
            save_runs(HERE / "runs_main.npz", stage_main(a.runs))
        elif st == "sens":
            (HERE / "sens.json").write_text(json.dumps(sens_stage(a.sens_runs), indent=1) + "\n")
        elif st == "assemble":
            (HERE / "results.json").write_text(json.dumps(assemble(a.runs), indent=1) + "\n")
        timing[st] = round(time.time() - t0, 1)
        tm_path.write_text(json.dumps(timing, indent=1) + "\n")
        print(f"stage {st}: {timing[st]} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
