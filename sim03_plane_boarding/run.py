"""Episode 2 (script 02): plane boarding. 10,000 runs per policy x variant, seed 10,000.

Writes ``results.json`` (the single source of every number), ``runs_<stage>.npz`` (per-run board times, so every
paired figure can be recomputed) and ``traces_run1.npz`` (run 1 of seven cases, for the animation).

    uv run python sim03_plane_boarding/run.py [--runs 10000] [--sens-runs 1000]
                                                           [--stage main|long|sens|traces|audit|assemble|all]

Stages are separate so each stays well under ten minutes; ``assemble`` merges them into results.json.
Common random numbers: run index i uses the same tie keys, stow draws and swap keys for every policy and variant.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim03_plane_boarding.model import EXTRA_POLICIES, POLICIES, Params, board, draw, draw_extra  # noqa: E402

SEED = 10_000
HERE = pathlib.Path(__file__).resolve().parent
CHUNK = 5000
FIVE = ("blocks", "back_to_front", "random", "wilma", "steffen")
# [S2] Table 1, measured, seconds (one trial each) and [S1] Fig. 5 mean steps (order only used)
S2_SECONDS = {"steffen": 216, "wilma": 253, "random": 284, "back_to_front": 371, "blocks": 414}
S1_STEPS = {"steffen": 1312, "wilma": 2750, "random": 2846, "blocks": 4727, "back_to_front": 6276, "front_to_back": 6373}


def salt(p: Params) -> int:
    return p.rows


def draws(p: Params, runs: int, start: int = 0):
    D = [draw(SEED, salt(p), i, p.n) for i in range(start, start + runs)]
    return [np.stack(x) for x in zip(*D)]


def draws_extra(p: Params, runs: int, start: int = 0):
    """Bag keys and Weibull keys for the audit runs (a separate stream from ``draws``)."""
    D = [draw_extra(SEED, salt(p), i, p.n) for i in range(start, start + runs)]
    return [np.stack(x) for x in zip(*D)]


def run_case(p: Params, policy: str, U, G, SW, swap_share: float = 0.0, EX=None) -> dict:
    out = {"board_s": [], "max_stowing": [], "avg_stowing": []}
    for a in range(0, U.shape[0], CHUNK):
        ex = None if EX is None else (EX[0][a:a + CHUNK], EX[1][a:a + CHUNK])
        r = board(p, policy, U[a:a + CHUNK], G[a:a + CHUNK], SW[a:a + CHUNK], swap_share, extra=ex)
        for k in out:
            out[k].append(r[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def stage_runs(stage: str, runs: int) -> dict:
    """Return {case_key: arrays} for a stage. case_key = 'variant|policy'."""
    base = Params()
    res = {}
    if stage == "main":
        U, G, SW = draws(base, runs)
        for pol in POLICIES:
            res[f"base|{pol}"] = run_case(base, pol, U, G, SW)
        nb = base.with_(mean_stow_s=0.0)
        for pol in POLICIES:
            res[f"nobags|{pol}"] = run_case(nb, pol, U, G, SW)
        for pol in ("steffen", "wilma"):
            res[f"swap10|{pol}"] = run_case(base, pol, U, G, SW, swap_share=base.swap_share)
    elif stage == "long":
        lp = base.with_(rows=30)
        U, G, SW = draws(lp, runs)
        for pol in POLICIES:
            res[f"long|{pol}"] = run_case(lp, pol, U, G, SW)
    else:
        raise ValueError(stage)
    return res


# audit runs : variant -> (Params changes, policies). Every variant is
# 10,000 paired flights on the same draws as stage "main". "back_to_front" is the neat order (random within a row);
# "back_to_front_ordered" is [S2]'s (window, middle, aisle inside a row).
ALL_SEVEN = POLICIES + EXTRA_POLICIES
AUDIT_VARIANTS = {
    "base": ({}, EXTRA_POLICIES),
    "getup2": ({"shuffle_s": 2}, ("random", "back_to_front")),
    "bag75": ({"bag_share": 0.75}, ("random", "back_to_front")),
    "real": ({"door_gap_s": 4, "stow_dist": "weibull", "weibull_shape": 1.7, "mean_stow_s": 14.0, "shuffle_s": 5}, ALL_SEVEN),
    "slow": ({"door_gap_s": 4}, ALL_SEVEN),
}


def audit_stage(runs: int) -> dict:
    base = Params()
    U, G, SW = draws(base, runs)
    EX = draws_extra(base, runs)
    res = {}
    for var, (kw, pols) in AUDIT_VARIANTS.items():
        for pol in pols:
            res[f"{var}|{pol}"] = run_case(base.with_(**kw), pol, U, G, SW, EX=EX)
            print(f"  audit {var}|{pol}: mean {res[f'{var}|{pol}']['board_s'].mean():.1f} s", flush=True)
    return res


def summarise(a: dict) -> dict:
    t = a["board_s"]
    q = np.percentile(t, [5, 50, 95])
    return {
        "runs": int(t.size),
        "mean_board_s": round(float(t.mean()), 2), "median_board_s": round(float(q[1]), 2),
        "p5_board_s": round(float(q[0]), 2), "p95_board_s": round(float(q[2]), 2),
        "mean_board_min": round(float(t.mean()) / 60, 3), "median_board_min": round(float(q[1]) / 60, 3),
        "p5_board_min": round(float(q[0]) / 60, 3), "p95_board_min": round(float(q[2]) / 60, 3),
        "sd_board_s": round(float(t.std(ddof=1)), 2),
        "mean_max_stowing": round(float(a["max_stowing"].mean()), 3),
        "mean_avg_stowing": round(float(a["avg_stowing"].mean()), 3),
    }


def paired(a, b) -> dict:
    """Run-by-run comparison of board times: share where a is strictly faster than b, ties, mean difference b - a."""
    d = b - a
    return {"share_a_faster": round(float((d > 0).mean()), 4), "share_tie": round(float((d == 0).mean()), 4),
            "share_b_faster": round(float((d < 0).mean()), 4),
            "mean_b_minus_a_s": round(float(d.mean()), 2), "se_s": round(float(d.std(ddof=1) / np.sqrt(d.size)), 2)}


def rank_check(means: dict, ref: dict) -> dict:
    order = sorted(FIVE, key=lambda k: means[k])
    ref_order = sorted(FIVE, key=lambda k: ref[k])
    pairs = [(a, b) for i, a in enumerate(FIVE) for b in FIVE[i + 1:]]
    concordant = sum((means[a] < means[b]) == (ref[a] < ref[b]) for a, b in pairs)
    return {"simulated_order": order, "reference_order": ref_order, "exact_match": order == ref_order,
            "concordant_pairs": int(concordant), "of_pairs": len(pairs),
            "disagreeing_pairs": [f"{a} vs {b}" for a, b in pairs if (means[a] < means[b]) != (ref[a] < ref[b])]}


def sens_stage(runs: int) -> dict:
    base = Params()
    U, G, SW = draws(base, runs)
    settings = {"base": base,
                "stow_2.5": base.with_(mean_stow_s=2.5), "stow_10": base.with_(mean_stow_s=10.0),
                "shuffle_0": base.with_(shuffle_s=0), "shuffle_2": base.with_(shuffle_s=2),
                "shuffle_10": base.with_(shuffle_s=10)}
    out = {}
    for name, p in settings.items():
        t = {pol: run_case(p, pol, U, G, SW)["board_s"] for pol in POLICIES}
        means = {k: float(v.mean()) for k, v in t.items()}
        out[name] = {"mean_board_s": {k: round(v, 1) for k, v in means.items()},
                     "order_five": sorted(FIVE, key=lambda k: means[k]),
                     "random_beats_blocks": paired(t["random"], t["blocks"])["share_a_faster"],
                     "wilma_minus_random_s": round(means["wilma"] - means["random"], 1),
                     "steffen_over_blocks": round(means["steffen"] / means["blocks"], 3)}
    return {"runs": runs, "settings": {k: {"mean_stow_s": p.mean_stow_s, "shuffle_s": p.shuffle_s} for k, p in settings.items()},
            "results": out}


def traces_stage(path: pathlib.Path) -> dict:
    """Run index 0 (run 1) of seven cases. Arrays are indexed by SEAT ID = row * 6 + col (row 0 next to the door).
    {case}_pos [T, N] aisle cell (= row while walking), {case}_state [T, N] (0 not entered, 1 walking/queueing,
    2 stowing, 3 shuffling, 4 seated), {case}_stowing [T] number stowing, {case}_order queue of seat ids,
    {case}_seat_tick / _enter_tick [N] (seated after tick; first tick in the aisle). Row t = after tick t (t seconds + 1)."""
    out, info = {}, {}
    base = Params()
    cases = {"random": ("base", "random"), "blocks": ("base", "blocks"), "steffen": ("base", "steffen"),
             "nobags_random": ("nobags", "random"), "nobags_blocks": ("nobags", "blocks"),
             # added for the long video 
             "back_to_front": ("base", "back_to_front"), "nobags_back_to_front": ("nobags", "back_to_front")}
    U, G, SW = draws(base, 1)
    for name, (var, pol) in cases.items():
        p = base.with_(mean_stow_s=0.0) if var == "nobags" else base
        r = board(p, pol, U, G, SW, trace=True)
        order = r["order"][0]
        T = r["trace_pos"].shape[0]
        pos = np.zeros((T, p.n), np.int16); st = np.zeros((T, p.n), np.int8)
        pos[:, order] = r["trace_pos"][:, 0]; st[:, order] = r["trace_state"][:, 0]
        seat = np.zeros(p.n, np.int32); ent = np.zeros(p.n, np.int32)
        seat[order] = r["seat_tick"][0]; ent[order] = r["enter_tick"][0]
        out.update({f"{name}_pos": pos, f"{name}_state": st, f"{name}_stowing": r["trace_stowing"][:, 0],
                    f"{name}_order": order.astype(np.int16), f"{name}_seat_tick": seat, f"{name}_enter_tick": ent})
        info[name] = {"board_s": float(r["board_s"][0]), "max_stowing": int(r["max_stowing"][0]),
                      "avg_stowing": round(float(r["avg_stowing"][0]), 3)}
    out["rows"] = np.int64(base.rows); out["seats_per_row"] = np.int64(base.seats_per_row); out["seed"] = np.int64(SEED)
    np.savez_compressed(path, **out)
    return info


def save_runs(path, res):
    np.savez_compressed(path, **{f"{c}|{k}": v.astype(np.float32 if v.dtype.kind == "f" else v.dtype)
                                 for c, a in res.items() for k, v in a.items()})


def load_runs(path):
    d = np.load(path)
    res = {}
    for key in d.files:
        c, k = key.rsplit("|", 1)
        res.setdefault(c, {})[k] = d[key].astype(np.float64)
    return res


def assemble(runs: int) -> dict:
    base = Params()
    main = load_runs(HERE / "runs_main.npz"); lng = load_runs(HERE / "runs_long.npz")
    allr = {**main, **lng}
    T = {k: v["board_s"] for k, v in allr.items()}
    sec = lambda variant: {pol: summarise(allr[f"{variant}|{pol}"]) for pol in POLICIES if f"{variant}|{pol}" in allr}
    r = {"seed": SEED, "runs": runs,
         "params": {"rows": base.rows, "seats_per_row": base.seats_per_row, "passengers": base.n, "long_rows": 30,
                    "long_passengers": 30 * 6, "mean_stow_s": base.mean_stow_s, "stow_shape": base.stow_shape,
                    "shuffle_s": base.shuffle_s, "walk_s_per_row": base.tick_s, "swap_share": base.swap_share,
                    "block_rows": base.block_rows, "long_block_rows": 10},
         "base": sec("base"), "nobags": sec("nobags"), "swap10": sec("swap10"), "long": sec("long")}
    b = lambda v, pol: T[f"{v}|{pol}"]
    mean = lambda v, pol: float(b(v, pol).mean())
    pw = {
        "random_vs_blocks": paired(b("base", "random"), b("base", "blocks")),
        "random_vs_back_to_front": paired(b("base", "random"), b("base", "back_to_front")),
        "blocks_vs_back_to_front": paired(b("base", "blocks"), b("base", "back_to_front")),
        "wilma_vs_random": paired(b("base", "wilma"), b("base", "random")),
        "steffen_vs_wilma": paired(b("base", "steffen"), b("base", "wilma")),
        "steffen_vs_random": paired(b("base", "steffen"), b("base", "random")),
        "steffen_vs_blocks": paired(b("base", "steffen"), b("base", "blocks")),
        "nobags_random_vs_blocks": paired(b("nobags", "random"), b("nobags", "blocks")),
        "nobags_random_vs_back_to_front": paired(b("nobags", "random"), b("nobags", "back_to_front")),
        "long_random_vs_blocks": paired(b("long", "random"), b("long", "blocks")),
        "swap10_steffen_vs_wilma": paired(b("swap10", "steffen"), b("swap10", "wilma")),
        "swap10_steffen_vs_random": paired(b("swap10", "steffen"), b("base", "random")),
    }
    r["paired"] = pw
    gap = lambda v: (mean(v, "blocks") - mean(v, "random")) / mean(v, "random")
    r["nobags_gap"] = {
        "base_blocks_over_random_pct": round(100 * gap("base"), 2), "nobags_blocks_over_random_pct": round(100 * gap("nobags"), 2),
        "base_blocks_minus_random_s": round(mean("base", "blocks") - mean("base", "random"), 2),
        "nobags_blocks_minus_random_s": round(mean("nobags", "blocks") - mean("nobags", "random"), 2),
        "nobags_blocks_mean_s": round(mean("nobags", "blocks"), 2), "nobags_random_mean_s": round(mean("nobags", "random"), 2),
        "nobags_means_s": {pol: round(mean("nobags", pol), 2) for pol in POLICIES}}
    ratio = lambda v: mean(v, "blocks") / mean(v, "steffen")
    r["scaling"] = {"blocks_over_steffen_12": round(ratio("base"), 3), "blocks_over_steffen_30": round(ratio("long"), 3),
                    "steffen_over_blocks_12": round(1 / ratio("base"), 3), "steffen_over_blocks_30": round(1 / ratio("long"), 3),
                    "random_over_steffen_12": round(mean("base", "random") / mean("base", "steffen"), 3),
                    "random_over_steffen_30": round(mean("long", "random") / mean("long", "steffen"), 3),
                    "blocks_minus_steffen_s_12": round(mean("base", "blocks") - mean("base", "steffen"), 1),
                    "blocks_minus_steffen_s_30": round(mean("long", "blocks") - mean("long", "steffen"), 1)}
    pen = lambda pol: mean("swap10", pol) / mean("base", pol) - 1
    r["swap10_penalty"] = {"steffen_pct": round(100 * pen("steffen"), 2), "wilma_pct": round(100 * pen("wilma"), 2),
                           "steffen_s": round(mean("swap10", "steffen") - mean("base", "steffen"), 2),
                           "wilma_s": round(mean("swap10", "wilma") - mean("base", "wilma"), 2),
                           "swapped_passengers": int(round(base.swap_share * base.n)),
                           "steffen_swap10_vs_random_mean_pct": round(100 * (mean("swap10", "steffen") / mean("base", "random") - 1), 2)}
    means = {pol: mean("base", pol) for pol in POLICIES}
    r["rank"] = {"mean_s": {k: round(v, 1) for k, v in means.items()},
                 "simulated_order_all_six": sorted(POLICIES, key=lambda k: means[k]),
                 "s2_measured_s": S2_SECONDS, "s1_steps": S1_STEPS,
                 "vs_s2": rank_check(means, S2_SECONDS), "vs_s1": rank_check(means, S1_STEPS),
                 "ratio_blocks_over_steffen_s2": round(S2_SECONDS["blocks"] / S2_SECONDS["steffen"], 3),
                 "ratio_blocks_over_steffen_s1": round(S1_STEPS["blocks"] / S1_STEPS["steffen"], 3),
                 "ratio_blocks_over_random_s2": round(S2_SECONDS["blocks"] / S2_SECONDS["random"], 3),
                 "ratio_random_over_wilma_s2": round(S2_SECONDS["random"] / S2_SECONDS["wilma"], 3)}
    r["estimate"] = {"serial_bound_s": base.n * base.mean_stow_s, "serial_bound_min": base.n * base.mean_stow_s / 60,
                     "parallel_bound_s": base.seats_per_row * base.mean_stow_s,
                     "parallel_plus_walk_s": base.seats_per_row * base.mean_stow_s + base.rows}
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
    stages = ["main", "long", "sens", "traces", "audit", "assemble"] if a.stage == "all" else [a.stage]
    tm_path = HERE / "timing.json"
    timing = json.loads(tm_path.read_text()) if tm_path.exists() else {}
    for st in stages:
        t0 = time.time()
        if st in ("main", "long"):
            save_runs(HERE / f"runs_{st}.npz", stage_runs(st, a.runs))
        elif st == "audit":
            save_runs(HERE / "runs_audit.npz", audit_stage(a.runs))
        elif st == "sens":
            (HERE / "sens.json").write_text(json.dumps(sens_stage(a.sens_runs), indent=1) + "\n")
        elif st == "traces":
            print(json.dumps(traces_stage(HERE / "traces_run1.npz"), indent=1))
        elif st == "assemble":
            res = assemble(a.runs)
            (HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")
        timing[st] = round(time.time() - t0, 1)
        tm_path.write_text(json.dumps(timing, indent=1) + "\n")
        print(f"stage {st}: {timing[st]} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
