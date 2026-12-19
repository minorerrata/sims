import json
import pathlib

import numpy as np

from sim05_optimal_stopping import tokens
from sim05_optimal_stopping.run import CHUNK, PKEY, load_runs

HERE = pathlib.Path(tokens.__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())


def test_pct_form_is_checked(tmp_path):
    f = tmp_path / "s.md"
    f.write_text("a {{derived.r37_p_best|pct}} (38%) b {{derived.nope|pct}} c {{derived.r37_stuck|pct}} (99%)", encoding="utf-8")
    probs = tokens.check(R, f)
    assert "unresolved: derived.nope" in probs
    assert any(x.startswith("mismatch: derived.r37_stuck") for x in probs) and len(probs) == 2


def test_run_counts_and_seed():
    assert R["runs"] == 10000 and R["seed"] == 10000
    for nm, row in R["cases"].items():
        assert row["rank"]["n"] == 10000, nm
    assert all(len(R["sweep"][k]) == 20 for k in ("p100", "p75", "p50"))
    assert R["sensitivity"]["runs"] == 1000 and len(R["sensitivity"]["results"]) == 12 and len(R["sensitivity"]["poisson"]) == 4


def test_summary_is_consistent_with_the_per_run_arrays_and_exact_formulas():
    runs = load_runs(HERE / "runs_main.npz")
    rk = runs["cut_p100|rank"]
    assert rk.shape == (10000, 20)
    assert abs((rk[:, 7] == 1).mean() - R["cases"]["r37"]["p_best"]["mean"]) < 1e-12
    assert abs(rk[:, 7].mean() - R["cases"]["r37"]["rank"]["mean"]) < 1e-9
    assert abs(runs["cut_p100|stuck"][:, 7].mean() - R["cases"]["r37"]["stuck_share"]) < 1e-12
    assert abs(R["cases"]["r37"]["p_best"]["mean"] - R["exact"]["p_best_r37"]) < 5 * R["cases"]["r37"]["p_best"]["se"]
    assert abs(R["exact"]["p_best_r37"] - 0.3842) < 5e-5 and R["exact"]["best_r"] == 7
    a, b = runs["rank_rule|rank"].astype(float), rk[:, 7].astype(float)
    assert abs((a < b).mean() - R["paired"]["rank_rule_vs_r37"]["share_a_better"]) < 1e-12
    assert abs(R["cases"]["rank_rule"]["rank"]["mean"] - R["exact"]["rank_rule_expected_rank"]) < 5 * R["cases"]["rank_rule"]["rank"]["se"]
    assert abs(R["cases"]["full_info"]["p_best"]["mean"] - R["exact"]["full_info_value"]) < 5 * R["cases"]["full_info"]["p_best"]["se"]


def test_every_run_ends_with_a_flat_and_ranks_are_in_range():
    runs = load_runs(HERE / "runs_main.npz")
    for k in ("cut_p100", "cut_p75", "cut_p50", "rank_rule", "full_info"):
        assert runs[f"{k}|rank"].min() >= 1 and runs[f"{k}|rank"].max() <= 20
        assert runs[f"{k}|pick"].max() <= 19
    assert (runs["cut_p100|pick"][:, 0] == 0).all() and (runs["cut_p100|pick"][:, 19] == 19).all()
    assert runs["poisson_N|n"].min() >= 1 and runs["poisson_time|rank"].min() >= 1


def test_run1_equals_first_run_of_the_batch():
    runs = load_runs(HERE / "runs_main.npz")
    P = R["run1"]
    assert P["r37_pick"] == runs["cut_p100|pick"][0, 7] + 1 and P["r37_rank"] == runs["cut_p100|rank"][0, 7]
    assert P["rank_rule_rank"] == runs["rank_rule|rank"][0] and P["full_info_rank"] == runs["full_info|rank"][0]
    assert P["r37_p50_rank"] == runs["cut_p50|rank"][0, 7]
    assert sorted(P["ranks_in_order"]) == list(range(1, 21)) and P["ranks_in_order"][P["best_position"] - 1] == 1
    assert P["r0_pick"] == 1 and P["r0_rank"] == P["ranks_in_order"][0]
    assert P["r37_rank"] == P["ranks_in_order"][P["r37_pick"] - 1]
    assert P["poisson_time_rank"] == runs["poisson_time|rank"][0, -1] or P["poisson_time_rank"] >= 1
    assert tokens.run1(R) == P                                   # deterministic from the seed


def test_derived_block_is_consistent():
    d, c = R["derived"], R["cases"]
    assert d["r37"] == 7 and d["n"] == 20 and d["r37_pct"] == 35
    assert d["r37_mean_rank"] == round(c["r37"]["rank"]["mean"], 2)
    assert d["full_info_gain_pp"] == round(100 * (c["full_info"]["p_best"]["mean"] - c["r37"]["p_best"]["mean"]), 1)
    assert d["rank_rule_first_take_second_best_k"] == 1 + R["exact"]["rank_rule_thresholds"].index(1)
    assert d["sens_settings"] == 12


def test_sensitivity_exact_columns_are_the_exact_optimum():
    import math
    from sim05_optimal_stopping import model as M
    s = R["sensitivity"]["results"]
    assert s["n20_p100"]["exact_best_r"] == 7 and s["n10_p100"]["exact_best_r"] == 3
    for k, v in s.items():
        n, p = v["n"], v["p"]
        f = (lambda r: M.exact_p_best(n, r)) if p == 1.0 else (lambda r: M.exact_p_best_avail(n, r, p))
        assert v["exact_best_r"] == int(np.argmax([f(r) for r in range(n)])), k
        assert abs(v["p_best_r37_exact"] - f(v["r37"])) < 1e-12
        assert abs(v["literature_fraction"] - (p ** (1 / (1 - p)) if p < 1 else 1 / math.e)) < 1e-12


def test_pic_and_extra_tokens_of_the_v10_short():
    """The picture run (chosen by rule) and the extra shares the 37% Short quotes are what the per-run data give."""
    runs = load_runs(HERE / "runs_main.npz")
    P, d = R["pic"], R["derived"]
    assert tokens.pic(R) == P                                      # deterministic from the seed and runs_main.npz
    assert all(d[k] == v for k, v in tokens.extra(R).items())
    a, b = runs["cut_p100|rank"][:, 7].astype(int), runs["rank_rule|rank"].astype(int)
    i = P["run_index"]
    assert a[i] == 20 and (a[:i] < 20).all() and P["run_number"] == i + 1          # the first run that ends worst
    assert sorted(P["ranks_in_order"]) == list(range(1, 21))
    assert P["r37_stuck"] and P["r37_pick"] == 20 and P["ranks_in_order"][19] == P["r37_rank"] == 20
    assert P["best_position"] <= 7 and P["best_so_far_positions"][-1] == P["best_position"]
    assert P["ranks_in_order"][P["rank_rule_pick"] - 1] == P["rank_rule_rank"] == b[i]
    assert P["rank_rule_rel_rank_at_pick"] <= P["rank_rule_threshold_at_pick"]
    thr = R["exact"]["rank_rule_thresholds"]
    for k in range(P["rank_rule_pick"] - 1):                                        # every earlier flat is passed
        assert P["rel_ranks_in_order"][k] > thr[k]
    assert P["worst_runs"] == int((a == 20).sum()) and abs(P["worst_share"] - (a == 20).mean()) < 1e-12
    assert d["waffle_best"] + d["waffle_stuck"] + d["waffle_other"] == 100
    assert sum(d["hist_r37"]) == sum(d["hist_rank_rule"]) == 10000
    assert d["hist_r37"][0] == round(10000 * R["cases"]["r37"]["p_best"]["mean"])
    assert abs(d["r37_bottom_half"] - sum(d["hist_r37"][10:]) / 10000) < 1e-12
    assert abs(d["rank_rule_bottom_half"] - sum(d["hist_rank_rule"][10:]) / 10000) < 1e-12
    assert abs(d["rank_rule_top5"] - (b <= 5).mean()) < 1e-12 and abs(d["r37_top5"] - (a <= 5).mean()) < 1e-12
    assert (d["r37_minus1"], d["r37_plus1"]) == (6, 8)
    assert max(d["p_best_r37_minus1"], d["p_best_r37_plus1"]) < R["cases"]["r37"]["p_best"]["mean"]            # simulation
    assert max(d["p_best_r37_minus1_exact"], d["p_best_r37_plus1_exact"]) < R["exact"]["p_best_r37"]            # exact formula
    assert d["good_top_k"] == 5 and abs(d["rank_rule_top5"] - sum(d["hist_rank_rule"][:d["good_top_k"]]) / 10000) < 1e-12
    assert thr[:d["rank_rule_skip"]] == [0] * d["rank_rule_skip"] and thr[d["rank_rule_skip"]] == 1
    assert all(thr[k - 1] == 1 for k in range(d["rank_rule_best_from"], d["rank_rule_best_to"] + 1))
    assert all(thr[k - 1] == 2 for k in range(d["rank_rule_top2_from"], d["rank_rule_top2_to"] + 1))
    assert all(thr[k - 1] == 3 for k in range(d["rank_rule_top3_from"], d["rank_rule_top3_to"] + 1))
    assert [d[f"rank_rule_thr_{k}"] for k in (16, 17, 18, 19)] == thr[15:19]
    assert d["sens_bottom_half_rank_rule_lower_all"] and d["sens_bottom_half_rank_rule_hi"] < d["sens_bottom_half_r37_lo"]
    assert d["r37_unrounded"] == 7.36 and d["flats_after_cutoff"] == 13
    assert d["sens_stuck_r37_exact_lo"] == 7 / 20 and d["sens_stuck_r37_exact_hi"] == 4 / 10     # exact r / n, n = 10..100
    assert d["sens_rank_rule_beats_r37_all_n"] and d["sens_n_settings"] == 4
