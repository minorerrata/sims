import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
"""Add the derived and run-1 tokens to results.json, then check every {{token}} in a script.

    uv run python -I sim04_bus_bunching/tokens.py
    uv run python -I sim04_bus_bunching/tokens.py --script PATH_TO_SCRIPT.md

With ``--script PATH`` only that file is checked (results.json is not rewritten). The check fails if a token does not
resolve, or if the value written beside it in brackets disagrees with results.json at the precision shown.
Token keys are dotted paths into results.json, e.g. ``derived.none_wait_min`` or ``cases.none.mean_wait_s.mean``.
"""

import json
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sim04_bus_bunching.model import Params, arrival_times, draws, initial_state, simulate  # noqa: E402
from sim04_bus_bunching.run import SEED, case_params, metrics  # noqa: E402

SCRIPT = HERE.parent / "scripts" / "04_bus_bunching.md"


def mmss(seconds: float) -> str:
    s = int(round(float(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def run1(r: dict) -> dict:
    """Run index 0 of the four cases, recomputed from the seed (deterministic)."""
    p0 = Params()
    out = {"run_index": 0}
    for case, pol in (("none", "none"), ("schedule_hold", "schedule_hold"), ("headway_hold", "headway_hold"), ("extra_bus", "none")):
        p = case_params(p0, case)
        E, Z, U = draws(SEED, p, 1)
        m = metrics(p, simulate(p, pol, E, Z, U))
        out[f"{case}_wait_min"] = round(float(m["mean_wait_s"][0]) / 60, 2)
        out[f"{case}_share_gt_H"] = round(float(m["share_wait_gt_H"][0]), 4)
        out[f"{case}_headway_cv"] = round(float(m["headway_cv"][0]), 3)
        out[f"{case}_bunch_time_share"] = round(float(m["bunch_time_share"][0]), 4)
        out[f"{case}_t_first_bunch_min"] = None if np.isnan(m["t_first_bunch_s"][0]) else round(float(m["t_first_bunch_s"][0]) / 60, 1)
    return out


def derived(r: dict) -> dict:
    c, k, p, pw, fit = r["cases"], r["kill"], r["params"], r["paired"], r["fit"]
    mean = lambda case, key: c[case][key]["mean"]
    sens = r["sensitivity"]["results"]
    S = lambda f: [f(v) for v in sens.values()]
    d = {
        "stops": p["n_stops"], "buses": p["buses"], "extra_buses": p["extra_bus_buses"], "headway_min": p["headway_min"],
        "loop_min": p["sched_loop_min"], "free_loop_min": p["free_loop_min"], "half_headway_min": p["headway_min"] / 2,
        "timepoints": p["timepoints"], "boarders_per_visit": p["expected_boarders_per_visit"],
        "hours_measured": p["meas_min"] / 60, "bunch_threshold_min": p["bunch_threshold_min"],
        "none_wait_min": round(mean("none", "mean_wait_s") / 60, 2),
        "schedule_wait_min": round(mean("schedule_hold", "mean_wait_s") / 60, 2),
        "headway_wait_min": round(mean("headway_hold", "mean_wait_s") / 60, 2),
        "extra_wait_min": round(mean("extra_bus", "mean_wait_s") / 60, 2),
        "none_wait_ratio": round(mean("none", "wait_over_half_H"), 2),
        "headway_wait_ratio": round(mean("headway_hold", "wait_over_half_H"), 2),
        "none_wait_over_half_headway": round(mean("none", "wait_over_half_headway"), 2),
        "none_cv": round(mean("none", "headway_cv"), 2), "headway_hold_cv": round(mean("headway_hold", "headway_cv"), 2),
        "none_share_gt_H": mean("none", "share_wait_gt_H"), "none_share_gt_2H": mean("none", "share_wait_gt_2H"),
        "headway_share_gt_H": mean("headway_hold", "share_wait_gt_H"),
        "none_bunch_runs": k["k1_bunching_appears"]["none_any_bunch_share"],
        "none_t_first_min": round(k["k1_bunching_appears"]["none_median_t_first_min"], 0),
        "none_bunch_time_share": k["k1_bunching_appears"]["none_bunch_time_share"],
        "none_bus_in_bunch": k["k1_bunching_appears"]["none_bus_share"],
        "headway_beats_none": pw["headway_hold_vs_none|mean_wait_s"]["share_a_lower"],
        "wait_cut_pct_headway": round(k["k3_holding"]["wait_cut_headway_pct"], 1),
        "trip_cut_min_headway": round(-pw["headway_hold_vs_none|trip_s"]["mean_b_minus_a"] / 60, 2),
        "trip_cut_min_schedule": round(-pw["schedule_hold_vs_none|trip_s"]["mean_b_minus_a"] / 60, 2),
        "headway_trip_beats_none": pw["headway_hold_vs_none|trip_s"]["share_a_lower"],
        "none_trip_min": round(mean("none", "trip_s") / 60, 2), "headway_trip_min": round(mean("headway_hold", "trip_s") / 60, 2),
        "none_loop_min": round(mean("none", "loop_time_s") / 60, 1), "headway_loop_min": round(mean("headway_hold", "loop_time_s") / 60, 1),
        "schedule_loop_min": round(mean("schedule_hold", "loop_time_s") / 60, 1),
        "headway_vs_schedule_wait_share": pw["headway_hold_vs_schedule_hold|mean_wait_s"]["share_a_lower"],
        "headway_vs_schedule_wait_gap_s": round(pw["headway_hold_vs_schedule_hold|mean_wait_s"]["mean_b_minus_a"], 1),
        "extra_vs_none_min": round(pw["extra_bus_vs_none|mean_wait_s"]["mean_b_minus_a"] / 60, 2),
        "extra_vs_none_share": pw["extra_bus_vs_none|mean_wait_s"]["share_a_lower"],
        "extra_vs_headway_min": round(-pw["extra_bus_vs_headway_hold|mean_wait_s"]["mean_b_minus_a"] / 60, 2),
        "crowd_bus_share": k["k6_crowding"]["bus_share"], "crowd_pax_share": k["k6_crowding"]["pax_share"],
        "load_bus": round(k["k6_crowding"]["load_bus"], 1), "load_pax": round(k["k6_crowding"]["load_pax"], 1),
        "pax_above_plan": k["k6_crowding"]["pax_above_plan"], "bus_above_plan": k["k6_crowding"]["bus_above_plan"],
        "threes_long_followed2": k["threes"]["none"]["long_followed2"], "threes_long_followed3": k["threes"]["none"]["long_followed3"],
        "threes_all_followed2": k["threes"]["none"]["all_followed2"], "threes_all_followed3": k["threes"]["none"]["all_followed3"],
        "formula_obs_over_pred_none": round(fit["none"]["ratio_obs_over_formula"], 3),
        "exact_obs_over_pred_none": round(fit["none"]["ratio_obs_over_exact"], 3),
        "cap_event_share_none": mean("none", "cap_event_share"),
        "sens_none_ratio_min": min(S(lambda v: v["wait_over_half_H_none"])), "sens_none_ratio_max": max(S(lambda v: v["wait_over_half_H_none"])),
        "sens_hold_beats_none_wait_min": min(S(lambda v: v["holds_beat_none_wait"])),
        "sens_hold_beats_none_trip_min": min(S(lambda v: v["holds_beat_none_trip"])),
        "sens_bunch_runs_min": min(S(lambda v: v["any_bunch_ever_none"])),
        "wait_first_half_hour_min": r["profile"]["none"]["wait_min_by_half_hour"][0],
        "wait_last_half_hour_min": r["profile"]["none"]["wait_min_by_half_hour"][-1],
        # added for the Short 
        "extra_vs_none_s": round(pw["extra_bus_vs_none|mean_wait_s"]["mean_b_minus_a"], 1),
        "wait_cut_min_headway": round(pw["headway_hold_vs_none|mean_wait_s"]["mean_b_minus_a"] / 60, 2),
        "fleet_increase_pct": round(100.0 * (p["extra_bus_buses"] - p["buses"]) / p["buses"], 1),
        "extra_bunch_time_share": mean("extra_bus", "bunch_time_share"),
        "headway_mean_hold_s": round(mean("headway_hold", "mean_hold_s_tp"), 0),
        "headway_hold_share_tp": mean("headway_hold", "hold_share_tp"),
        "ride_rise_s_headway": round(mean("headway_hold", "ride_s") - mean("none", "ride_s"), 0),
        "extra_wait_cut_pct": round(100.0 * pw["extra_bus_vs_none|mean_wait_s"]["mean_b_minus_a"] / mean("none", "mean_wait_s"), 1),
        "loop_slower_pct": round(100.0 * (mean("headway_hold", "loop_time_s") / mean("none", "loop_time_s") - 1.0), 1),
        "sens_settings": len(sens),
        "sens_extra_gain_min_lo": round(min(S(lambda v: -v["extra_vs_none_wait_min"])), 1),
        "sens_extra_gain_min_hi": round(max(S(lambda v: -v["extra_vs_none_wait_min"])), 1),
        "sens_hold_vs_extra_min_lo": round(min(S(lambda v: v["extra_vs_headway_wait_min"])), 1),
        "sens_hold_vs_extra_min_hi": round(max(S(lambda v: v["extra_vs_headway_wait_min"])), 1),
        "sens_trip_gain_headway_min_lo": round(min(S(lambda v: v["mean_trip_min"]["none"] - v["mean_trip_min"]["headway_hold"])), 1),
        "sens_trip_gain_headway_min_hi": round(max(S(lambda v: v["mean_trip_min"]["none"] - v["mean_trip_min"]["headway_hold"])), 1),
        "sens_wait_cut_headway_min_lo": round(min(S(lambda v: v["mean_wait_min"]["none"] - v["mean_wait_min"]["headway_hold"])), 1),
        "sens_wait_cut_headway_min_hi": round(max(S(lambda v: v["mean_wait_min"]["none"] - v["mean_wait_min"]["headway_hold"])), 1),
        "sens_same_wait_order": all(v["order_wait"] == ["headway_hold", "schedule_hold", "extra_bus", "none"] for v in sens.values()),
    }
    return d


# ---------------------------------------------------------------- picture tokens (run 1),
GRID_RUNS = 35          # small rings shown in the "every run" shot: runs 1 to 35
PACK_WINDOW_S = 60.0    # "at once" for the picture: service starts at one stop within this many seconds
MECH_WINDOW_S = 900.0   # the mechanism shot (round 1): the 15 minutes before the first pair bunches
S3_LAPSE_END_S = 5332.0  # the first time-lapse (round 1) runs from 0 to this simulated time (4.0 s at x1333)


def _log_run(case: str, runs: int = 1):
    p = case_params(Params(), case)
    E, Z, U = draws(SEED, p, runs)
    pol = "none" if case == "extra_bus" else case
    return p, simulate(p, pol, E, Z, U, keep_log=True), arrival_times(p, E)


def _services(p, o, r: int = 0) -> dict:
    """stop -> [(start, depart, bus, boarded, load on leaving)] in order of service start."""
    out = {s: [] for s in range(p.n_stops)}
    for b in range(p.buses):
        for j in range(int((o["logt"][r, b] < 1e6).sum())):
            out[int(o["logn"][r, b, j]) % p.n_stops].append(
                (float(o["logt"][r, b, j]), float(o["logd"][r, b, j]), b, int(o["logm"][r, b, j]), int(o["loglo"][r, b, j])))
    for v in out.values():
        v.sort()
    return out


def _passengers(p, o, arr, sv: dict, r: int = 0) -> list:
    """FIFO replay of the service log: (stop, index in the stop's arrival list, arrive, board, wait, service index)."""
    pax = []
    for s in range(p.n_stops):
        h = int(o["head0"][r, s])
        for i, (st, _dp, _b, m, _lo) in enumerate(sv[s]):
            for q in range(h, h + m):
                a = float(arr[r, s, q])
                pax.append((s, q, a, st, max(0.0, st - a), i))
            h += m
    return pax


def _gaps(p, o, t: float, r: int = 0):
    """Buses sorted by position at time t and the gap (stops) ahead of each, positions as model.snapshots()."""
    n0, A0, _ = initial_state(p)
    u = []
    for b in range(p.buses):
        k = int((o["logt"][r, b] < 1e6).sum())
        T = np.concatenate([[A0[b] - p.tau_f], o["logt"][r, b, :k]])
        Nn = np.concatenate([[n0[b] - 1.0], o["logn"][r, b, :k].astype(float)])
        u.append(np.interp(t, T, Nn))
    pos = np.array(u) % p.n_stops
    order = np.argsort(pos)
    ps = pos[order]
    return order, np.diff(ps, append=ps[0] + p.n_stops)


def _in_bunch(p, g):
    small = g < p.bunch_frac * p.n_stops / p.buses
    return small | np.roll(small, 1)


def pic(r: dict) -> dict:
    """Facts of run 1 that the Short draws. Every choice is by a stated rule, none by eye.

    YOU: among passengers who arrive in the measured window of the uncontrolled run, those whose bus is followed
    at that stop by two or more further buses within PACK_WINDOW_S of its arrival; of those, the longest wait
    (ties: lowest stop, then earliest arrival)."""
    p, o, arr = _log_run("none")
    sv = _services(p, o)
    pax = _passengers(p, o, arr, sv)
    meas = [x for x in pax if p.warm_s <= x[2] <= p.t_meas_end]
    cand = [x for x in meas if x[5] + 2 < len(sv[x[0]]) and sv[x[0]][x[5] + 2][0] - x[3] <= PACK_WINDOW_S]
    s, q, a, st, w, i = min(cand, key=lambda x: (-x[4], x[0], x[2]))
    pack = [e for e in sv[s][i:] if e[0] - st <= PACK_WINDOW_S]
    out = {
        "replay_wait_min": round(float(np.mean([x[4] for x in meas])) / 60, 2),      # must equal run1.none_wait_min
        "you_stop": s, "you_index": q, "you_arrive_s": round(a, 1), "you_board_s": round(st, 1), "you_wait_s": round(w),
        "you_missed_by_s": round(a - sv[s][i - 1][1]), "you_missed_bus": sv[s][i - 1][2] + 1,
        "you_bus": pack[0][2] + 1, "you_bus_load": pack[0][4], "you_stop_boarders": pack[0][3],
        "pack_size": len(pack), "pack_span_s": round(pack[-1][0] - pack[0][0]), "pack_buses": [e[2] + 1 for e in pack],
        "pack_loads": [e[4] for e in pack], "pack_followers_load": int(sum(e[4] for e in pack[1:])),
    }
    out.update({f"pack_load_{k + 1}": e[4] for k, e in enumerate(pack)})
    # the route at the two ends of the hook: gaps (stops) at your arrival and when your bus arrives
    for name, t in (("arrive", a), ("board", st)):
        order, g = _gaps(p, o, t)
        out[f"gaps_at_{name}"] = [round(float(x), 2) for x in g]
        out[f"order_at_{name}"] = [int(b) + 1 for b in order]
    # bunching from the even start
    snaps = np.arange(0.0, p.t_meas_end + 1e-9, 60.0)
    t_first = t_all = None
    for t in snaps:
        order, g = _gaps(p, o, t)
        inb = _in_bunch(p, g)
        if t_first is None and inb.any():
            t_first = t
            k = int(np.argmax(g < p.bunch_frac * p.n_stops / p.buses))
            follow, lead = int(order[k]), int(order[(k + 1) % p.buses])
        if t_all is None and inb.all():
            t_all = t
            out["all_bunched_gaps"] = [round(float(x), 2) for x in g]
            out["all_bunched_pairs"] = int((g < p.bunch_frac * p.n_stops / p.buses).sum())
    out["first_bunch_min"] = round(t_first / 60)
    out["all_bunched_min"] = round(t_all / 60)
    out["even_gap_stops"] = round(p.n_stops / p.buses, 2)
    out["bunch_gap_stops"] = round(p.bunch_frac * p.n_stops / p.buses, 2)
    # the mechanism, at YOUR stop: the last visit of the first pair's leader before the first bunch, and its follower's
    le = [e for e in sv[s] if e[2] == lead and e[0] < t_first][-1]
    fo = [e for e in sv[s] if e[2] == follow and e[0] > le[0]][0]
    prev = [e for e in sv[s] if e[0] < le[0]][-1]
    out.update({
        "mech_stop": s, "mech_lead_bus": lead + 1, "mech_follow_bus": follow + 1,
        "mech_lead_start_s": round(le[0], 1), "mech_follow_start_s": round(fo[0], 1),
        "mech_lead_gap_min": round((le[0] - prev[0]) / 60, 1), "mech_follow_gap_min": round((fo[0] - le[0]) / 60, 1),
        "mech_lead_board": le[3], "mech_follow_board": fo[3],
        "mech_lead_stop_s": round(le[1] - le[0]), "mech_follow_stop_s": round(fo[1] - fo[0]),
        "mech_lead_load": le[4], "mech_follow_load": fo[4],
    })
    # round 1: the mechanism as a time-lapse of the 15 minutes before the first bunch (all stops, both buses)
    w0, w1 = t_first - MECH_WINDOW_S, t_first
    picked = lambda b: int(sum(e[3] for v in sv.values() for e in v if e[2] == b and w0 <= e[0] <= w1))
    pair_gap = lambda t: float(dict(zip(*[[int(x) for x in _gaps(p, o, t)[0]], [float(x) for x in _gaps(p, o, t)[1]]]))[follow])
    out.update({
        "mech_window_start_s": round(w0), "mech_window_end_s": round(w1), "mech_window_start_min": round(w0 / 60),
        "mech_lead_picked": picked(lead), "mech_follow_picked": picked(follow),
        "mech_gap_start_stops": round(pair_gap(w0), 1), "mech_gap_end_stops": round(pair_gap(w1), 1),
    })
    out["recap_bunched_buses_none"] = int(_in_bunch(p, _gaps(p, o, a)[1]).sum())      # round 2: the race counter ends on this
    order, g = _gaps(p, o, S3_LAPSE_END_S)
    out["lapse_end_s"] = round(S3_LAPSE_END_S)
    out["lapse_end_bunched_buses"] = int(_in_bunch(p, g).sum())
    # the same passenger in the paired runs (description only), and the other cases' pictures
    for case in ("extra_bus", "headway_hold"):
        pc, oc, ac = _log_run(case)
        svc = _services(pc, oc)
        me = [x for x in _passengers(pc, oc, ac, svc) if x[0] == s and x[1] == q][0]
        out[f"you_wait_{case}_s"] = round(me[4])
        order, g = _gaps(pc, oc, a)                                   # the recap rings are all drawn at YOUR arrival time
        out[f"recap_gaps_{case}"] = [round(float(x), 2) for x in g]
        out[f"recap_bunched_buses_{case}"] = int(_in_bunch(pc, g).sum())
        mins = []; seventh = []
        for t in snaps:
            order, g = _gaps(pc, oc, t)
            mins.append(float(g.min()))
            if case == "extra_bus":
                seventh.append(bool(_in_bunch(pc, g)[list(order).index(pc.buses - 1)]))
        if case == "extra_bus":
            out["extra_bus7_first_bunch_min"] = round(float(snaps[int(np.argmax(seventh))]) / 60)
            win = snaps >= pc.warm_s
            out["extra_bus7_bunch_share"] = round(float(np.mean(np.array(seventh)[win])), 2)
            order, g = _gaps(pc, oc, pc.warm_s + pc.meas_s - 1800.0)      # 3 h on the service clock
            out["extra_gaps_at_3h"] = [round(float(x), 2) for x in g]
            out["extra_order_at_3h"] = [int(b) + 1 for b in order]
            out["extra_max_gap_stops_3h"] = round(float(g.max()), 1)
            out["extra_bus7_in_bunch_3h"] = bool(_in_bunch(pc, g)[list(order).index(pc.buses - 1)])
        else:
            out["hold_min_gap_stops"] = round(min(mins), 2)
            stays = [(e[1] - e[0], e[0], e[2], st_) for st_, v in svc.items() if st_ % pc.tp_every == 0
                     for e in v if pc.warm_s <= e[0] <= pc.t_meas_end]
            d, t0, b, st_ = max(stays)
            hgap = lambda t: float(dict(zip(*[[int(x) for x in _gaps(pc, oc, t)[0]], [float(x) for x in _gaps(pc, oc, t)[1]]]))[b])
            prev_dep = max(e[1] for e in svc[st_] if e[0] < t0)
            out.update({"hold_ahead_left_s": round(prev_dep, 1), "hold_release_s": round(t0 + d, 1),
                        "hold_gap_arrive_stops": round(hgap(t0), 1), "hold_gap_release_stops": round(hgap(t0 + d), 1)})
            out.update({"hold_longest_stay_s": round(d), "hold_longest_start_s": round(t0, 1), "hold_longest_bus": b + 1,
                        "hold_longest_stop": st_, "hold_checkpoints": [x for x in range(pc.n_stops) if x % pc.tp_every == 0]})
    # the grid of small rings: runs 1 to GRID_RUNS, uncontrolled
    pg, og, _ = _log_run("none", GRID_RUNS)
    fb = og["t_first_bunch_s"] / 60
    out.update({"grid_runs": GRID_RUNS, "grid_all_bunched": bool(og["any_bunch_ever"].all()),
                "grid_first_bunch_min_lo": round(float(np.nanmin(fb))), "grid_first_bunch_min_hi": round(float(np.nanmax(fb)))})
    return out


def hmm(seconds: float) -> str:
    """Service clock as h:mm (floor), as the running clock on screen shows it."""
    m = int(float(seconds) // 60)
    return f"{m // 60}:{m % 60:02d}"


def clock_block(r: dict) -> dict:
    out = {f"{case}_wait": mmss(v["mean_wait_s"]["mean"]) for case, v in r["cases"].items()}
    out.update({f"{case}_trip": mmss(v["trip_s"]["mean"]) for case, v in r["cases"].items()})
    if "pic" in r:
        out.update({"you_wait": mmss(r["pic"]["you_wait_s"]), "you_wait_extra_bus": mmss(r["pic"]["you_wait_extra_bus_s"]),
                    "you_wait_headway_hold": mmss(r["pic"]["you_wait_headway_hold_s"]),
                    "hold_longest_stay": mmss(r["pic"]["hold_longest_stay_s"]),
                    "hold_target": mmss(r["params"]["hold_target_min"] * 60),
                    "trip_cut_headway": mmss(r["paired"]["headway_hold_vs_none|trip_s"]["mean_b_minus_a"]),
                    "you_arrive": hmm(r["pic"]["you_arrive_s"]), "you_board": hmm(r["pic"]["you_board_s"]),
                    "first_bunch": hmm(r["pic"]["first_bunch_min"] * 60), "all_bunched": hmm(r["pic"]["all_bunched_min"] * 60),
                    "mech_lead": hmm(r["pic"]["mech_lead_start_s"]), "mech_follow": hmm(r["pic"]["mech_follow_start_s"]),
                    "hold_longest_start": hmm(r["pic"]["hold_longest_start_s"]),
                    "extra_bus7_first_bunch": hmm(r["pic"]["extra_bus7_first_bunch_min"] * 60)})
    return out


def lookup(r: dict, key: str):
    node = r
    for part in key.split("."):
        node = node[part]
    return node


def check(r: dict, script: pathlib.Path = SCRIPT) -> list[str]:
    if not script.exists():
        return []  # the narration scripts are not part of this repository
    text = script.read_text(encoding="utf-8")
    problems = []
    for m in re.finditer(r"\{\{([a-z0-9_.]+)(?:\\?\|[a-z]+)?\}\}`?(?: \(([^)]*)\))?", text):
        key, shown = m.group(1), m.group(2)
        if key.endswith(".") or key in {"policy.key", "params.key", "token"} or "..." in key:
            continue
        try:
            val = lookup(r, key)
        except (KeyError, TypeError):
            problems.append(f"unresolved: {key}")
            continue
        if shown:
            num = re.search(r"-?[\d,]*\.?\d+", shown)
            if num and isinstance(val, (int, float)) and not isinstance(val, bool):
                txt = num.group(0).replace(",", "")
                x = float(txt)
                if "%" in shown and abs(val) <= 1:
                    val = val * 100
                dec = len(txt.split(".")[1]) if "." in txt else 0
                if abs(round(float(val), dec) - x) > 10 ** (-dec) * 0.51 + 1e-9:
                    problems.append(f"mismatch: {key} shown {shown!r}, results {val}")
            elif isinstance(val, str) and val not in re.split(r"[^\d:]+", shown):
                problems.append(f"mismatch: {key} shown {shown!r}, results {val!r}")
    return problems


def main() -> int:
    path = HERE / "results.json"
    r = json.loads(path.read_text())
    if "--script" in sys.argv:
        script = pathlib.Path(sys.argv[sys.argv.index("--script") + 1]).resolve()
        problems = check(r, script)
        print(f"{len(re.findall(r'[{][{]', script.read_text(encoding='utf-8')))} token placeholders in {script.name}")
        print("\n".join(problems) if problems else "token check: all tokens resolve and match")
        return 1 if problems else 0
    r["run1"] = run1(r)
    r["derived"] = derived(r)
    r["pic"] = pic(r)
    r["clock"] = clock_block(r)
    path.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"run1": r["run1"], "derived": r["derived"], "pic": r["pic"], "clock": r["clock"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
