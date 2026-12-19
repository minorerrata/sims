"""Episode 5 (Run It 10,000 Times): the 37 % rule (optimal stopping) as flat hunting. 10,000 runs per case, seed 10,000.

Writes ``results.json`` (the single source of every number), ``runs_main.npz`` (per-run rank, pick and stuck flag of every
policy, so every paired figure can be recomputed) and ``sens.json`` (1,000 runs per sensitivity setting).

    uv run python -I sim05_optimal_stopping/run.py [--runs 10000] [--sens-runs 1000]
                                                                [--stage main|sens|assemble|all]

Common random numbers: run index i uses the same flats, the same order and the same availability coins in every policy
and variant (the draw depends only on seed, n and i).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim05_optimal_stopping import model as M  # noqa: E402

SEED = 10_000
HERE = pathlib.Path(__file__).resolve().parent
CHUNK = 1000
N = 20                                  # base number of flats (assumed)
AVAIL = (1.0, 0.75, 0.5)                # availability of a flat the rule would take (assumed)
PKEY = {1.0: "p100", 0.75: "p75", 0.5: "p50"}
LAM = 20.0                              # Poisson rate over a window of 1: mean 20 flats (assumed, = base n)
TGRID = [round(0.05 * i, 2) for i in range(20)] + [round(1 / math.e, 4)]
TGRID.sort()
C_INV_E = round(1 / math.e, 4)
SENS_N = (10, 20, 50, 100)
SENS_LAM = (5.0, 10.0, 20.0, 50.0)


def r37(n: int) -> int:
    """The 37 % cut-off: round(n / e) flats passed (n = 20 -> 7)."""
    return int(round(n / math.e))


def cut_arrays(S, V, p: float):
    """Cut-off sweep r = 0..n-1 at availability p on the given flats: dict of (runs, n) arrays."""
    n = S.shape[1]
    R = M.ranks_from_scores(S); B = M.best_so_far(S)
    real = B if p >= 1.0 else B & (V < p)
    pick, stuck = M.cutoff_all(real)
    return M.outcome(M.take(R, pick), pick, stuck, n)


def other_policies(S, rule_thr, d):
    n = S.shape[1]
    R = M.ranks_from_scores(S); B = M.best_so_far(S)
    out = {}
    pk, st = M.rank_rule_pick(M.rel_ranks(S), rule_thr)
    out["rank_rule"] = M.outcome(M.take(R, pk), pk, st, n)
    pk, st = M.fullinfo_pick(S, B, d)
    out["full_info"] = M.outcome(M.take(R, pk), pk, st, n)
    return out


def poisson_arrays(E, S, lam: float):
    """Time cut-offs on TGRID, the count rule r = 7 and the oracle round(N / e), all on the same flats."""
    w = M.poisson_world(E, S, lam)
    out = {"N": w["N"]}
    cols = [M.poisson_time_rule(w, c) for c in TGRID]
    out["time"] = {"rank": np.stack([c[2] for c in cols], 1), "pick": np.stack([c[0] for c in cols], 1),
                   "stuck": np.stack([c[1] for c in cols], 1)}
    pk, st, rk = M.poisson_count_rule(w, r37(N))
    out["count7"] = {"rank": rk, "pick": pk, "stuck": st}
    pk, st, rk = M.poisson_count_rule(w, np.rint(w["N"] / math.e).astype(int))
    out["oracle"] = {"rank": rk, "pick": pk, "stuck": st}
    return out


def stage_main(runs: int) -> dict:
    """Per-run arrays for the base case (n = 20), keyed 'case|metric'."""
    thr, _ = M.rank_rule(N)
    d, _ = M.fullinfo_thresholds(N)
    acc: dict = {}

    def add(case, o):
        for k in ("rank", "pick", "stuck"):
            acc.setdefault(f"{case}|{k}", []).append(np.asarray(o[k]))

    for a in range(0, runs, CHUNK):
        n_ = min(CHUNK, runs - a)
        S, V = M.draws(SEED, N, n_, a)
        for p in AVAIL:
            add(f"cut_{PKEY[p]}", cut_arrays(S, V, p))
        for k, o in other_policies(S, thr, d).items():
            add(k, o)
        E, S2 = M.poisson_draws(SEED, n_, a)
        po = poisson_arrays(E, S2, LAM)
        add("poisson_time", po["time"]); add("poisson_count7", po["count7"]); add("poisson_oracle", po["oracle"])
        acc.setdefault("poisson_N|n", []).append(po["N"])
    return {k: np.concatenate(v) for k, v in acc.items()}


def save_runs(path, res):
    np.savez_compressed(path, **{k: (v.astype(np.uint8) if v.dtype != bool else v) for k, v in res.items()})


def load_runs(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------- summaries
def summ(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {"n": 0}
    q = np.percentile(x, [5, 50, 95])
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(q[1]), "p5": float(q[0]), "p95": float(q[2]),
            "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0, "se": float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0}


def share(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    m = float(x.mean())
    return {"mean": m, "se": float(math.sqrt(max(m * (1 - m), 0.0) / x.size))}


def policy_row(n: int, rank, pick, stuck, no_flat=None) -> dict:
    """Metrics of one policy over runs (1-D arrays). rank 0 marks 'no flat at all' (Poisson world only)."""
    rank = np.asarray(rank, dtype=np.float64); stuck = np.asarray(stuck, dtype=bool); pick = np.asarray(pick, dtype=np.float64)
    ok = rank > 0
    lim = M.top10_limit(n) if np.ndim(n) == 0 else np.maximum(1, np.ceil(0.1 * n))
    rk = np.where(ok, rank, np.nan)
    row = {"p_best": share(ok & (rank == 1)), "p_top3": share(ok & (rank <= 3)), "p_top10pct": share(ok & (rank <= lim)),
           "rank": summ(rk), "stuck_share": share(stuck & ok)["mean"],
           "stuck_rank": summ(np.where(stuck & ok, rank, np.nan)), "views": summ(np.where(ok, pick + 1, np.nan))}
    return row


def flat(row: dict) -> dict:
    """Compact scalar view of a policy row."""
    return {"p_best": row["p_best"]["mean"], "se_best": row["p_best"]["se"], "p_top3": row["p_top3"]["mean"],
            "p_top10pct": row["p_top10pct"]["mean"], "mean_rank": row["rank"]["mean"], "median_rank": row["rank"]["median"],
            "stuck_share": row["stuck_share"], "stuck_mean_rank": row["stuck_rank"].get("mean"),
            "stuck_median_rank": row["stuck_rank"].get("median"), "mean_views": row["views"]["mean"]}


def sweep(n: int, rank2, pick2, stuck2, p: float | None = None) -> list:
    out = []
    for r in range(n):
        f = flat(policy_row(n, rank2[:, r], pick2[:, r], stuck2[:, r]))
        f["r"] = r; f["frac"] = r / n
        f["exact_p_best"] = M.exact_p_best(n, r) if p is None or p >= 1.0 else M.exact_p_best_avail(n, r, p)
        f["exact_stuck"] = M.exact_stuck(n, r) if p is None or p >= 1.0 else None
        out.append(f)
    return out


def paired(a, b) -> dict:
    """Run-by-run on a rank (lower is better): share where a is strictly better than b, ties, mean b - a, SE."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    d = b - a
    return {"share_a_better": float((d > 0).mean()), "share_tie": float((d == 0).mean()), "share_b_better": float((d < 0).mean()),
            "mean_b_minus_a": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(d.size)),
            "best_only_a": float(((a == 1) & (b != 1)).mean()), "best_only_b": float(((b == 1) & (a != 1)).mean())}


def argbest(sw: list, key: str, high: bool = True) -> int:
    v = [s[key] for s in sw]
    return int(np.argmax(v) if high else np.argmin(v))


def exact_opt(n: int, p: float) -> int:
    return M.best_r([M.exact_p_best(n, r) if p >= 1 else M.exact_p_best_avail(n, r, p) for r in range(n)])


# ---------------------------------------------------------------- sensitivity (each setting from scratch, 1,000 runs)
def sens_setting(n: int, p: float, runs: int) -> dict:
    S, V = M.draws(SEED, n, runs)
    o = cut_arrays(S, V, p)
    sw = sweep(n, o["rank"], o["pick"], o["stuck"], p)
    thr, exp_rank = M.rank_rule(n)
    d, val = M.fullinfo_thresholds(n, 4001)
    oth = other_policies(S, thr, d)
    rr = flat(policy_row(n, oth["rank_rule"]["rank"], oth["rank_rule"]["pick"], oth["rank_rule"]["stuck"]))
    fi = flat(policy_row(n, oth["full_info"]["rank"], oth["full_info"]["pick"], oth["full_info"]["stuck"]))
    r0 = r37(n)
    eo = exact_opt(n, p)
    return {
        "n": n, "p": p, "r37": r0, "exact_best_r": eo, "exact_best_frac": eo / n, "literature_fraction": (p ** (1 / (1 - p)) if p < 1 else 1 / math.e),
        "sim_best_r": argbest(sw, "p_best"), "sim_best_r_top3": argbest(sw, "p_top3"), "sim_best_r_rank": argbest(sw, "mean_rank", False),
        "p_best_r37_sim": sw[r0]["p_best"], "p_best_r37_exact": sw[r0]["exact_p_best"],
        "p_best_at_exact_opt_exact": sw[eo]["exact_p_best"], "p_best_at_exact_opt_sim": sw[eo]["p_best"],
        "stuck_share_r37": sw[r0]["stuck_share"], "stuck_mean_rank_r37": sw[r0]["stuck_mean_rank"],
        "mean_rank_r37": sw[r0]["mean_rank"], "mean_rank_best_simple": sw[argbest(sw, "mean_rank", False)]["mean_rank"],
        "p_top3_r37": sw[r0]["p_top3"], "p_top3_best_simple": sw[argbest(sw, "p_top3")]["p_top3"],
        "rank_rule_mean_rank": rr["mean_rank"], "rank_rule_expected_rank_dp": exp_rank, "rank_rule_p_best": rr["p_best"],
        "full_info_p_best": fi["p_best"], "full_info_p_best_dp": val, "full_info_mean_rank": fi["mean_rank"],
        "full_info_minus_r37_p_best": fi["p_best"] - sw[r0]["p_best"],
    }


def sens_poisson(lam: float, runs: int) -> dict:
    E, S = M.poisson_draws(SEED, runs)
    w = M.poisson_world(E, S, lam)
    po = poisson_arrays(E, S, lam)
    rows = []
    for j, c in enumerate(TGRID):
        rows.append({"c": c, **flat(policy_row(w["N"], po["time"]["rank"][:, j], po["time"]["pick"][:, j], po["time"]["stuck"][:, j]))})
    jb = int(np.argmax([x["p_best"] for x in rows]))
    jt = int(np.argmin([x["mean_rank"] for x in rows]))
    inv = TGRID.index(C_INV_E)
    return {"lam": lam, "mean_N": float(w["N"].mean()), "no_flat_share": float((w["N"] == 0).mean()), "best_c": rows[jb]["c"],
            "p_best_best_c": rows[jb]["p_best"], "best_c_rank": rows[jt]["c"], "p_best_inv_e": rows[inv]["p_best"],
            "stuck_inv_e": rows[inv]["stuck_share"], "mean_rank_inv_e": rows[inv]["mean_rank"],
            "count7_p_best": flat(policy_row(w["N"], po["count7"]["rank"], po["count7"]["pick"], po["count7"]["stuck"]))["p_best"],
            "oracle_p_best": flat(policy_row(w["N"], po["oracle"]["rank"], po["oracle"]["pick"], po["oracle"]["stuck"]))["p_best"]}


def sens_stage(runs: int) -> dict:
    out = {}
    for n in SENS_N:
        for p in AVAIL:
            out[f"n{n}_{PKEY[p]}"] = sens_setting(n, p, runs)
    pois = {f"lam{int(l)}": sens_poisson(l, runs) for l in SENS_LAM}
    return {"runs": runs, "results": out, "poisson": pois}


# ---------------------------------------------------------------- assemble
def assemble(runs: int) -> dict:
    R = load_runs(HERE / "runs_main.npz")
    n = N
    thr, exp_rank = M.rank_rule(n)
    d, fi_val = M.fullinfo_thresholds(n)
    r = {"seed": SEED, "runs": runs,
         "params": {"n": n, "sens_n": list(SENS_N), "availability": list(AVAIL), "r37": r37(n), "top10_limit": M.top10_limit(n),
                    "poisson_rate": LAM, "poisson_window": 1.0, "poisson_slots": M.M_POISSON, "time_grid": TGRID,
                    "sens_poisson_rates": list(SENS_LAM), "fullinfo_grid": M.GRID,
                    "score_distribution": "uniform(0,1) i.i.d. (full-information rule only)"}}
    cases = {}
    swp = {}
    for p in AVAIL:
        k = f"cut_{PKEY[p]}"
        swp[PKEY[p]] = sweep(n, R[f"{k}|rank"], R[f"{k}|pick"], R[f"{k}|stuck"], p)
    r["sweep"] = swp
    r["optimum"] = {}
    for p in AVAIL:
        sw = swp[PKEY[p]]
        r["optimum"][PKEY[p]] = {
            "p": p, "sim_best_r": argbest(sw, "p_best"), "exact_best_r": exact_opt(n, p),
            "exact_p_best_at_exact_best_r": sw[exact_opt(n, p)]["exact_p_best"],
            "sim_p_best_at_sim_best_r": sw[argbest(sw, "p_best")]["p_best"],
            "sim_best_r_top3": argbest(sw, "p_top3"), "sim_best_r_top10pct": argbest(sw, "p_top10pct"),
            "sim_best_r_mean_rank": argbest(sw, "mean_rank", False),
            "literature_fraction": (p ** (1 / (1 - p)) if p < 1 else 1 / math.e),
            "literature_r": (p ** (1 / (1 - p)) if p < 1 else 1 / math.e) * n}
    o1 = r["optimum"]["p100"]
    rb, r3, rr_ = o1["sim_best_r"], o1["sim_best_r_top3"], o1["sim_best_r_mean_rank"]
    names = {"r0": 0, "r37": r37(n), "r_best": rb, "r_top3": r3, "r_rank": rr_}
    r["names"] = names
    sweeps_raw = lambda p, key, rr: R[f"cut_{PKEY[p]}|{key}"][:, rr]
    rows = {nm: policy_row(n, sweeps_raw(1.0, "rank", rr), sweeps_raw(1.0, "pick", rr), sweeps_raw(1.0, "stuck", rr)) for nm, rr in names.items()}
    rows["rank_rule"] = policy_row(n, R["rank_rule|rank"], R["rank_rule|pick"], R["rank_rule|stuck"])
    rows["full_info"] = policy_row(n, R["full_info|rank"], R["full_info|pick"], R["full_info|stuck"])
    r["cases"] = rows
    rk = {nm: sweeps_raw(1.0, "rank", rr).astype(float) for nm, rr in names.items()}
    rk["rank_rule"] = R["rank_rule|rank"].astype(float); rk["full_info"] = R["full_info|rank"].astype(float)
    r["paired"] = {f"{a}_vs_{b}": paired(rk[a], rk[b]) for a, b in
                   (("r37", "r0"), ("r_best", "r37"), ("r_top3", "r37"), ("r_rank", "r37"), ("rank_rule", "r37"), ("rank_rule", "r_rank"),
                    ("full_info", "r37"), ("full_info", "r_best"))}
    # exact anchors and the two dynamic programmes
    r["exact"] = {"p_best_r37": M.exact_p_best(n, r37(n)), "stuck_r37": M.exact_stuck(n, r37(n)), "best_r": exact_opt(n, 1.0),
                  "p_best_best_r": M.exact_p_best(n, exact_opt(n, 1.0)),
                  "rank_rule_expected_rank": exp_rank, "rank_rule_thresholds": [int(t) for t in thr],
                  "rank_rule_expected_rank_n2000": M.rank_rule(2000)[1], "rank_rule_limit_literature": 3.8695,
                  "full_info_value": fi_val, "full_info_thresholds": [round(float(x), 4) for x in d],
                  "full_info_value_n500": M.fullinfo_thresholds(500, 8001)[1], "full_info_limit_literature": 0.5802,
                  "asymptotic_fraction_check": {}}
    for p in AVAIL:
        eo = exact_opt(1000, p)
        r["exact"]["asymptotic_fraction_check"][PKEY[p]] = {"n": 1000, "exact_best_r": eo, "exact_best_frac": eo / 1000,
                                                             "literature_fraction": (p ** (1 / (1 - p)) if p < 1 else 1 / math.e)}
    # Poisson world (unknown number of flats)
    Np = R["poisson_N|n"].astype(float)
    pr = {"mean_N": float(Np.mean()), "sd_N": float(Np.std(ddof=1)), "min_N": int(Np.min()), "max_N": int(Np.max()), "no_flat_share": float((Np == 0).mean())}
    time_rows = []
    for j, c in enumerate(TGRID):
        f = flat(policy_row(Np, R["poisson_time|rank"][:, j], R["poisson_time|pick"][:, j], R["poisson_time|stuck"][:, j]))
        time_rows.append({"c": c, **f})
    pr["time_sweep"] = time_rows
    pr["best_c"] = TGRID[int(np.argmax([x["p_best"] for x in time_rows]))]
    pr["best_c_rank"] = TGRID[int(np.argmin([x["mean_rank"] for x in time_rows]))]
    pr["inv_e"] = time_rows[TGRID.index(C_INV_E)]
    pr["count7"] = flat(policy_row(Np, R["poisson_count7|rank"], R["poisson_count7|pick"], R["poisson_count7|stuck"]))
    pr["oracle"] = flat(policy_row(Np, R["poisson_oracle|rank"], R["poisson_oracle|pick"], R["poisson_oracle|stuck"]))
    r["poisson"] = pr
    # kill criteria
    c37, cb = rows["r37"], rows["r_best"]
    sw1, sw5, sw75 = swp["p100"], swp["p50"], swp["p75"]
    r["kill"] = {
        "k1_best_about_37": {"sim_p_best": c37["p_best"]["mean"], "exact_p_best": r["exact"]["p_best_r37"], "inv_e": 1 / math.e,
                             "sim_best_r": rb, "exact_best_r": o1["exact_best_r"]},
        "k2_stuck": {"sim_stuck_share": c37["stuck_share"], "exact_stuck_share": r["exact"]["stuck_r37"], "one_over_e": 1 / math.e,
                     "stuck_mean_rank": c37["stuck_rank"]["mean"], "stuck_median_rank": c37["stuck_rank"]["median"],
                     "stuck_p5_p95": [c37["stuck_rank"]["p5"], c37["stuck_rank"]["p95"]],
                     "not_stuck_mean_rank": float((rows["r37"]["rank"]["mean"] * 1.0 - c37["stuck_share"] * c37["stuck_rank"]["mean"]) / (1 - c37["stuck_share"])),
                     "mediocre_threshold_rank": n / 2},
        "k3_good_flat": {"r37": r37(n), "best_r_top3": r3, "best_r_top10pct": o1["sim_best_r_top10pct"], "best_r_mean_rank": rr_,
                         "p_top3_at_r37": c37["p_top3"]["mean"], "p_top3_at_best_r_top3": rows["r_top3"]["p_top3"]["mean"],
                         "mean_rank_at_r37": c37["rank"]["mean"], "mean_rank_at_best_simple": rows["r_rank"]["rank"]["mean"],
                         "mean_rank_rank_rule": rows["rank_rule"]["rank"]["mean"], "rank_rule_dp": exp_rank,
                         "mean_rank_drop_pct_best_simple": 100 * (1 - rows["r_rank"]["rank"]["mean"] / c37["rank"]["mean"]),
                         "mean_rank_drop_pct_rank_rule": 100 * (1 - rows["rank_rule"]["rank"]["mean"] / c37["rank"]["mean"]),
                         "p_top3_best_cutoff_curve": [s["p_top3"] for s in sw1], "mean_rank_curve": [s["mean_rank"] for s in sw1]},
        "k4_full_info": {"p_best_full_info": rows["full_info"]["p_best"]["mean"], "p_best_r37": c37["p_best"]["mean"],
                         "gain_pp": 100 * (rows["full_info"]["p_best"]["mean"] - c37["p_best"]["mean"]),
                         "dp_value": fi_val, "large_margin_pp": 15.0,
                         "paired_better_than_r37_share": r["paired"]["full_info_vs_r37"]["best_only_a"],
                         "paired_worse_than_r37_share": r["paired"]["full_info_vs_r37"]["best_only_b"],
                         "mean_rank_full_info": rows["full_info"]["rank"]["mean"], "mean_rank_r37": c37["rank"]["mean"],
                         "stuck_full_info": rows["full_info"]["stuck_share"]},
        "k5_flats_go": {PKEY[p]: {"p": p, "sim_best_r": r["optimum"][PKEY[p]]["sim_best_r"], "exact_best_r": r["optimum"][PKEY[p]]["exact_best_r"],
                                  "p_best_at_best_r_exact": r["optimum"][PKEY[p]]["exact_p_best_at_exact_best_r"],
                                  "p_best_at_r7_exact": swp[PKEY[p]][r37(n)]["exact_p_best"],
                                  "best_r_top3": r["optimum"][PKEY[p]]["sim_best_r_top3"],
                                  "best_r_mean_rank": r["optimum"][PKEY[p]]["sim_best_r_mean_rank"],
                                  "mean_rank_at_best_r_rank": swp[PKEY[p]][r["optimum"][PKEY[p]]["sim_best_r_mean_rank"]]["mean_rank"]}
                        for p in AVAIL}}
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
