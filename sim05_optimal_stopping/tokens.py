import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
"""Add the derived, run-1 and picture-run (``pic``) tokens to results.json, then check every {{token}} in a script.

    uv run python -I sim05_optimal_stopping/tokens.py
    uv run python -I sim05_optimal_stopping/tokens.py --script PATH_TO_SCRIPT.md

With ``--script PATH`` only that file is checked (results.json is not rewritten). The check fails if a token does not
resolve, or if the value written beside it in brackets disagrees with results.json at the precision shown.
Token keys are dotted paths into results.json, e.g. ``derived.r37_p_best`` or ``cases.r37.p_best.mean``.
"""

import json
import math
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sim05_optimal_stopping import model as M  # noqa: E402
from sim05_optimal_stopping.run import (  # noqa: E402
    C_INV_E, LAM, N, SEED, SENS_N, TGRID, cut_arrays, load_runs, other_policies, poisson_arrays, r37,
)

SCRIPT = HERE.parent / "scripts" / "05_optimal_stopping.md"


def run1(r: dict) -> dict:
    """Run index 0 (the first 'rental season'): the flats in viewing order and what each policy ends with."""
    S, V = M.draws(SEED, N, 1)
    R = M.ranks_from_scores(S)
    thr, _ = M.rank_rule(N)
    d, _ = M.fullinfo_thresholds(N)
    oth = other_policies(S, thr, d)
    cut = cut_arrays(S, V, 1.0)
    cut75 = cut_arrays(S, V, 0.75)
    cut50 = cut_arrays(S, V, 0.5)
    out = {"run_index": 0, "ranks_in_order": [int(x) for x in R[0]], "best_position": int(np.argmin(R[0])) + 1,
           "best_so_far_positions": [int(i) + 1 for i in np.nonzero(M.best_so_far(S)[0])[0]]}
    nm = r["names"]
    for name, rr in nm.items():
        out[f"{name}_pick"] = int(cut["pick"][0, rr]) + 1
        out[f"{name}_rank"] = int(cut["rank"][0, rr])
        out[f"{name}_stuck"] = bool(cut["stuck"][0, rr])
    for k, o in oth.items():
        out[f"{k}_pick"] = int(o["pick"][0]) + 1
        out[f"{k}_rank"] = int(o["rank"][0])
    for key, c in (("p75", cut75), ("p50", cut50)):
        out[f"r37_{key}_pick"] = int(c["pick"][0, r37(N)]) + 1
        out[f"r37_{key}_rank"] = int(c["rank"][0, r37(N)])
    E, S2 = M.poisson_draws(SEED, 1)
    po = poisson_arrays(E, S2, LAM)
    j = TGRID.index(C_INV_E)
    out["poisson_flats"] = int(po["N"][0])
    out["poisson_time_pick"] = int(po["time"]["pick"][0, j]) + 1
    out["poisson_time_rank"] = int(po["time"]["rank"][0, j])
    return out


def _ordinal(k: int) -> str:
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def _waffle(shares, cells: int = 100) -> list[int]:
    """Whole cells per share, summing to ``cells`` (largest remainder)."""
    raw = [s * cells for s in shares]
    out = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: cells - sum(out)]:
        out[i] += 1
    return out


def pic(r: dict) -> dict:
    """The picture run of the 37% Short, chosen as a worst case: the first of the 10,000 runs in which
    the 37 % rule ends with the worst flat of the twenty (the writer fixed this rule after seeing run 1 and the first
    stuck runs). Everything else here is read off that run."""
    runs = load_runs(HERE / "runs_main.npz")
    r7 = r37(N)
    rk = runs["cut_p100|rank"][:, r7].astype(int)
    worst = np.nonzero(rk == N)[0]
    i = int(worst[0])
    S, _ = M.draws(SEED, N, 1, i)
    R = [int(x) for x in M.ranks_from_scores(S)[0]]
    Y = [int(x) for x in M.rel_ranks(S)[0]]
    thr = [int(x) for x in M.rank_rule(N)[0]]
    pk37 = int(runs["cut_p100|pick"][i, r7]) + 1
    pkrr = int(runs["rank_rule|pick"][i]) + 1
    stuck = runs["cut_p100|stuck"][:, r7].astype(bool)
    return {
        "rule": "first run in which the 37 % rule ends with the worst flat",
        "run_index": i, "run_number": i + 1,
        "first_stuck_run_number": int(np.nonzero(stuck)[0][0]) + 1,
        "ranks_in_order": R, "rel_ranks_in_order": Y,
        "best_position": R.index(1) + 1, "second_best_position": R.index(2) + 1,
        "best_so_far_positions": [k + 1 for k, y in enumerate(Y) if y == 1],
        "r37_pick": pk37, "r37_rank": int(rk[i]), "r37_rank_ordinal": _ordinal(int(rk[i])),
        "r37_stuck": bool(stuck[i]),
        "r37_first_choice_flat": r7 + 1, "r37_flats_passed_after_cutoff": pk37 - 1 - r7,
        "rank_rule_pick": pkrr, "rank_rule_rank": int(runs["rank_rule|rank"][i]),
        "rank_rule_rank_ordinal": _ordinal(int(runs["rank_rule|rank"][i])),
        "rank_rule_rel_rank_at_pick": Y[pkrr - 1], "rank_rule_threshold_at_pick": thr[pkrr - 1],
        "rank_rule_flats_passed": pkrr - 1,
        "worst_runs": int(worst.size), "worst_share": float((rk == N).mean()),
        "worst_share_of_stuck": float((rk[stuck] == N).mean()),
    }


def extra(r: dict) -> dict:
    """Figures the 37% Short needs that results.json did not carry: shares of the 10,000 base-case hunts by the rank
    of the flat ended with (from runs_main.npz), the lowering rule's schedule, and the bottom-half shares across the
    numbers of flats of the sensitivity (1,000 runs each, same draws as sens.json)."""
    runs = load_runs(HERE / "runs_main.npz")
    r7 = r37(N)
    a = runs["cut_p100|rank"][:, r7].astype(int)
    b = runs["rank_rule|rank"].astype(int)
    stuck = runs["cut_p100|stuck"][:, r7].astype(bool)
    thr = [int(x) for x in M.rank_rule(N)[0]]
    c = r["cases"]
    first = lambda y: 1 + next(k for k, v in enumerate(thr) if v >= y)       # first flat at which rank-so-far y is taken
    last = lambda y: max(k + 1 for k, v in enumerate(thr) if v == y)
    w = _waffle([c["r37"]["p_best"]["mean"], c["r37"]["stuck_share"], 1 - c["r37"]["p_best"]["mean"] - c["r37"]["stuck_share"]])
    bh = {}
    for n in SENS_N:
        S, V = M.draws(SEED, n, r["sensitivity"]["runs"])
        o = cut_arrays(S, V, 1.0)
        t, _ = M.rank_rule(n)
        pk, _st = M.rank_rule_pick(M.rel_ranks(S), t)
        bh[n] = (float((o["rank"][:, r37(n)] > n / 2).mean()), float((M.take(M.ranks_from_scores(S), pk) > n / 2).mean()))
    return {
        "r37_unrounded": round(N / math.e, 2), "target_pct": round(100 / math.e, 0),
        "flats_after_cutoff": N - r7,
        "r37_other_share": 1 - c["r37"]["p_best"]["mean"] - c["r37"]["stuck_share"],
        "waffle_best": w[0], "waffle_stuck": w[1], "waffle_other": w[2], "waffle_hunts_per_door": r["runs"] // 100,
        "r37_stuck_runs": int(stuck.sum()),
        "r37_bottom_half": float((a > N / 2).mean()), "rank_rule_bottom_half": float((b > N / 2).mean()),
        "r37_top5": float((a <= 5).mean()), "rank_rule_top5": float((b <= 5).mean()),
        "r37_minus1": r7 - 1, "r37_plus1": r7 + 1,                    # the neighbouring cut-offs
        "p_best_r37_minus1": r["sweep"]["p100"][r7 - 1]["p_best"], "p_best_r37_plus1": r["sweep"]["p100"][r7 + 1]["p_best"],
        "p_best_r37_minus1_exact": M.exact_p_best(N, r7 - 1), "p_best_r37_plus1_exact": M.exact_p_best(N, r7 + 1),
        "good_top_k": 5,                                             # "a good flat" in the 37% Short = one of the best five
        "r37_top_half": float((a <= N / 2).mean()), "rank_rule_top_half": float((b <= N / 2).mean()),
        "r37_worst_share": float((a == N).mean()), "rank_rule_worst_share": float((b == N).mean()),
        "rank_rule_reach_last": float((runs["rank_rule|pick"] == N - 1).mean()),
        "rank_rule_when_r37_stuck_mean_rank": round(float(b[stuck].mean()), 1),
        "rank_rule_better_when_r37_stuck": float((b[stuck] < a[stuck]).mean()),
        "r37_p95_rank": c["r37"]["rank"]["p95"], "rank_rule_p95_rank": c["rank_rule"]["rank"]["p95"],
        "hist_r37": [int(x) for x in np.bincount(a, minlength=N + 1)[1:]],
        "hist_rank_rule": [int(x) for x in np.bincount(b, minlength=N + 1)[1:]],
        "rank_rule_skip": thr.index(1), "rank_rule_best_from": first(1), "rank_rule_best_to": last(1),
        "rank_rule_top2_from": first(2), "rank_rule_top2_to": last(2),
        "rank_rule_top3_from": first(3), "rank_rule_top3_to": last(3),
        "rank_rule_thr_16": thr[15], "rank_rule_thr_17": thr[16], "rank_rule_thr_18": thr[17], "rank_rule_thr_19": thr[18],
        "half_n": N // 2, "mean_rank_random": (N + 1) / 2,
        "sens_n_settings": len(SENS_N), "sens_n_lo": min(SENS_N), "sens_n_hi": max(SENS_N),
        "sens_bottom_half_r37_lo": round(min(v[0] for v in bh.values()), 3),
        "sens_bottom_half_r37_hi": round(max(v[0] for v in bh.values()), 3),
        "sens_bottom_half_rank_rule_lo": round(min(v[1] for v in bh.values()), 3),
        "sens_bottom_half_rank_rule_hi": round(max(v[1] for v in bh.values()), 3),
        "sens_bottom_half_rank_rule_lower_all": all(v[1] < v[0] for v in bh.values()),
        "sens_stuck_r37_exact_lo": min(r37(n) / n for n in SENS_N), "sens_stuck_r37_exact_hi": max(r37(n) / n for n in SENS_N),
        "sens_rank_rule_beats_r37_all_n": all(v["rank_rule_mean_rank"] < v["mean_rank_r37"]
                                              for v in r["sensitivity"]["results"].values() if v["p"] == 1.0),
    }


def derived(r: dict) -> dict:
    c, k, ex, pw, sw, po = r["cases"], r["kill"], r["exact"], r["paired"], r["sweep"], r["poisson"]
    sens = r["sensitivity"]["results"]
    pois = r["sensitivity"]["poisson"]
    n, r7 = r["params"]["n"], r["params"]["r37"]
    S = lambda f: [f(v) for v in sens.values()]
    s100 = {key: v for key, v in sens.items() if v["p"] == 1.0}
    d = {
        "n": n, "r37": r7, "r37_pct": round(100 * r7 / n, 0), "top10_limit": r["params"]["top10_limit"], "mean_flats_poisson": po["mean_N"],
        "r37_p_best": c["r37"]["p_best"]["mean"], "r37_p_best_exact": ex["p_best_r37"], "inv_e": k["k1_best_about_37"]["inv_e"],
        "r37_p_best_miss": 1 - c["r37"]["p_best"]["mean"],
        "r37_p_top3": c["r37"]["p_top3"]["mean"], "r37_p_top10pct": c["r37"]["p_top10pct"]["mean"],
        "r37_mean_rank": round(c["r37"]["rank"]["mean"], 2), "r37_median_rank": c["r37"]["rank"]["median"],
        "r37_mean_views": round(c["r37"]["views"]["mean"], 1),
        "r37_stuck": c["r37"]["stuck_share"], "r37_stuck_exact": ex["stuck_r37"],
        "r37_stuck_mean_rank": round(c["r37"]["stuck_rank"]["mean"], 1), "r37_stuck_median_rank": c["r37"]["stuck_rank"]["median"],
        "r37_not_stuck_mean_rank": round(k["k2_stuck"]["not_stuck_mean_rank"], 2),
        "r0_p_best": c["r0"]["p_best"]["mean"], "r0_mean_rank": round(c["r0"]["rank"]["mean"], 2),
        "best_r": r["optimum"]["p100"]["sim_best_r"],
        "exact_best_r": ex["best_r"], "exact_best_p": ex["p_best_best_r"],
        "top3_best_r": r["optimum"]["p100"]["sim_best_r_top3"], "top10_best_r": r["optimum"]["p100"]["sim_best_r_top10pct"],
        "rank_best_r": r["optimum"]["p100"]["sim_best_r_mean_rank"],
        "top3_best_r_p_top3": c["r_top3"]["p_top3"]["mean"], "top3_best_r_p_best": c["r_top3"]["p_best"]["mean"],
        "rank_best_r_mean_rank": round(c["r_rank"]["rank"]["mean"], 2), "rank_best_r_p_best": c["r_rank"]["p_best"]["mean"],
        "rank_best_r_p_top3": c["r_rank"]["p_top3"]["mean"], "rank_best_r_stuck": c["r_rank"]["stuck_share"],
        "rank_best_r_views": round(c["r_rank"]["views"]["mean"], 1),
        "rank_rule_mean_rank": round(c["rank_rule"]["rank"]["mean"], 2), "rank_rule_dp": round(ex["rank_rule_expected_rank"], 2),
        "rank_rule_p_best": c["rank_rule"]["p_best"]["mean"], "rank_rule_p_top3": c["rank_rule"]["p_top3"]["mean"],
        "rank_rule_p_top10pct": c["rank_rule"]["p_top10pct"]["mean"], "rank_rule_views": round(c["rank_rule"]["views"]["mean"], 1),
        "rank_rule_n2000": round(ex["rank_rule_expected_rank_n2000"], 3), "rank_rule_limit": ex["rank_rule_limit_literature"],
        "rank_rule_first_take_second_best_k": 1 + ex["rank_rule_thresholds"].index(1),
        "rank_drop_pct_best_simple": round(k["k3_good_flat"]["mean_rank_drop_pct_best_simple"], 1),
        "rank_drop_pct_rank_rule": round(k["k3_good_flat"]["mean_rank_drop_pct_rank_rule"], 1),
        "top3_gain_pp": round(100 * (c["r_top3"]["p_top3"]["mean"] - c["r37"]["p_top3"]["mean"]), 1),
        "rank_rule_top3_gain_pp": round(100 * (c["rank_rule"]["p_top3"]["mean"] - c["r37"]["p_top3"]["mean"]), 1),
        "rank_rule_beats_r37_share": pw["rank_rule_vs_r37"]["share_a_better"],
        "r37_beats_rank_rule_share": pw["rank_rule_vs_r37"]["share_b_better"],
        "full_info_p_best": c["full_info"]["p_best"]["mean"], "full_info_dp": round(ex["full_info_value"], 4),
        "full_info_n500": round(ex["full_info_value_n500"], 4), "full_info_limit": ex["full_info_limit_literature"],
        "full_info_gain_pp": round(k["k4_full_info"]["gain_pp"], 1), "full_info_mean_rank": round(c["full_info"]["rank"]["mean"], 2),
        "full_info_p_top3": c["full_info"]["p_top3"]["mean"], "full_info_stuck": c["full_info"]["stuck_share"],
        "full_info_views": round(c["full_info"]["views"]["mean"], 1),
        "full_info_better_share": pw["full_info_vs_r37"]["best_only_a"], "full_info_worse_share": pw["full_info_vs_r37"]["best_only_b"],
        "full_info_ratio": round(c["full_info"]["p_best"]["mean"] / c["r37"]["p_best"]["mean"], 2),
        "p75_best_r": k["k5_flats_go"]["p75"]["exact_best_r"], "p50_best_r": k["k5_flats_go"]["p50"]["exact_best_r"],
        "p75_sim_best_r": k["k5_flats_go"]["p75"]["sim_best_r"], "p50_sim_best_r": k["k5_flats_go"]["p50"]["sim_best_r"],
        "p75_p_best_exact": k["k5_flats_go"]["p75"]["p_best_at_best_r_exact"], "p50_p_best_exact": k["k5_flats_go"]["p50"]["p_best_at_best_r_exact"],
        "p75_p_best_r7_exact": k["k5_flats_go"]["p75"]["p_best_at_r7_exact"], "p50_p_best_r7_exact": k["k5_flats_go"]["p50"]["p_best_at_r7_exact"],
        "p75_lit_r": round(r["optimum"]["p75"]["literature_r"], 1), "p50_lit_r": round(r["optimum"]["p50"]["literature_r"], 1),
        "p75_lit_frac": r["optimum"]["p75"]["literature_fraction"], "p50_lit_frac": r["optimum"]["p50"]["literature_fraction"],
        "p75_n1000_best_frac": ex["asymptotic_fraction_check"]["p75"]["exact_best_frac"],
        "p50_n1000_best_frac": ex["asymptotic_fraction_check"]["p50"]["exact_best_frac"],
        "p100_n1000_best_frac": ex["asymptotic_fraction_check"]["p100"]["exact_best_frac"],
        "p50_best_r_rank": k["k5_flats_go"]["p50"]["best_r_mean_rank"], "p75_best_r_rank": k["k5_flats_go"]["p75"]["best_r_mean_rank"],
        "p50_r37_stuck": sw["p50"][r7]["stuck_share"], "p75_r37_stuck": sw["p75"][r7]["stuck_share"],
        "p50_r37_mean_rank": round(sw["p50"][r7]["mean_rank"], 2), "p75_r37_mean_rank": round(sw["p75"][r7]["mean_rank"], 2),
        "p50_r37_p_best": sw["p50"][r7]["p_best"], "p75_r37_p_best": sw["p75"][r7]["p_best"],
        "poisson_inv_e_p_best": po["inv_e"]["p_best"], "poisson_inv_e_stuck": po["inv_e"]["stuck_share"],
        "poisson_inv_e_mean_rank": round(po["inv_e"]["mean_rank"], 2), "poisson_best_c": po["best_c"], "poisson_best_c_rank": po["best_c_rank"],
        "poisson_count7_p_best": po["count7"]["p_best"], "poisson_oracle_p_best": po["oracle"]["p_best"],
        "poisson_sd_n": round(po["sd_N"], 1), "poisson_min_n": po["min_N"], "poisson_max_n": po["max_N"],
        "sens_settings": len(sens),
        "sens_r37_p_best_lo": min(S(lambda v: v["p_best_r37_exact"] if v["p"] == 1.0 else 1)),
        "sens_r37_p_best_hi": max(S(lambda v: v["p_best_r37_exact"] if v["p"] == 1.0 else 0)),
        "sens_r37_p_best_exact_n10": sens["n10_p100"]["p_best_r37_exact"], "sens_r37_p_best_exact_n50": sens["n50_p100"]["p_best_r37_exact"],
        "sens_r37_p_best_exact_n100": sens["n100_p100"]["p_best_r37_exact"],
        "sens_exact_best_r_n10": sens["n10_p100"]["exact_best_r"], "sens_exact_best_r_n50": sens["n50_p100"]["exact_best_r"],
        "sens_exact_best_r_n100": sens["n100_p100"]["exact_best_r"],
        "sens_rank_r37_n10": round(sens["n10_p100"]["mean_rank_r37"], 1), "sens_rank_r37_n50": round(sens["n50_p100"]["mean_rank_r37"], 1),
        "sens_rank_r37_n100": round(sens["n100_p100"]["mean_rank_r37"], 1),
        "sens_rank_rule_n10": round(sens["n10_p100"]["rank_rule_mean_rank"], 1), "sens_rank_rule_n50": round(sens["n50_p100"]["rank_rule_mean_rank"], 1),
        "sens_rank_rule_n100": round(sens["n100_p100"]["rank_rule_mean_rank"], 1),
        "sens_rank_best_simple_n100": round(sens["n100_p100"]["mean_rank_best_simple"], 1),
        "sens_rank_best_r_n100": sens["n100_p100"]["sim_best_r_rank"], "sens_top3_best_r_n100": sens["n100_p100"]["sim_best_r_top3"],
        "sens_full_info_n10": round(sens["n10_p100"]["full_info_p_best"], 3), "sens_full_info_n50": round(sens["n50_p100"]["full_info_p_best"], 3),
        "sens_full_info_n100": round(sens["n100_p100"]["full_info_p_best"], 3),
        "sens_stuck_r37_lo": round(min(S(lambda v: v["stuck_share_r37"] if v["p"] == 1.0 else 1)), 3),
        "sens_stuck_r37_hi": round(max(S(lambda v: v["stuck_share_r37"] if v["p"] == 1.0 else 0)), 3),
        "sens_rank_rule_beats_r37_all": all(v["rank_rule_mean_rank"] < v["mean_rank_r37"] for v in sens.values()),
        "sens_full_info_beats_r37_all": all(v["full_info_p_best"] > v["p_best_r37_sim"] for v in sens.values()),
        "sens_full_info_gain_pp_lo": round(100 * min(S(lambda v: v["full_info_minus_r37_p_best"])), 1),
        "sens_full_info_gain_pp_hi": round(100 * max(S(lambda v: v["full_info_minus_r37_p_best"])), 1),
        "sens_p_earlier_all": all(sens[f"n{nn}_p75"]["exact_best_r"] < sens[f"n{nn}_p100"]["exact_best_r"]
                                  and sens[f"n{nn}_p50"]["exact_best_r"] < sens[f"n{nn}_p75"]["exact_best_r"] for nn in (10, 20, 50, 100)),
        "sens_poisson_inv_e_lo": round(min(v["p_best_inv_e"] for v in pois.values()), 3),
        "sens_poisson_inv_e_hi": round(max(v["p_best_inv_e"] for v in pois.values()), 3),
        "sens_poisson_stuck_lo": round(min(v["stuck_inv_e"] for v in pois.values()), 3),
        "sens_poisson_stuck_hi": round(max(v["stuck_inv_e"] for v in pois.values()), 3),
    }
    return d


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
    r["derived"] = {**derived(r), **extra(r)}
    r["pic"] = pic(r)
    path.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"run1": r["run1"], "derived": r["derived"], "pic": r["pic"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
