import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((HERE / "results.json").read_text())


def test_run_counts_and_seed():
    assert R["seed"] == 10000 and R["runs"] == 10000 and R["sweep_runs"] == 1000
    for k, c in R["headline"].items():
        assert c["runs"] == 10000, k


def test_headline_agrees_with_the_analytic_expectation():
    c = R["headline"]["crowd_N500"]
    # B: 250 people per lane at 1.111 s plus the 66.7 s ride; A is held by the stander lane (about 300 people)
    assert abs(c["B"]["clear_s"]["mean"] - (66.667 + 249 * 0.8 / 0.72)) < 1.5
    assert c["share_B_faster_clear"] > 0.99
    assert 0.83 < c["clear_ratio_B_over_A"] < 0.89
    x = R["crossover"]["fatigue_none"]["rise_24"]["clear_time"]
    assert abs(x["w_lo"] - 0.5) < 0.02 and abs(x["w_hi"] - R["analytic"]["w_window"][1]) < 0.02


def test_low_demand_walkers_save_about_the_ride_difference():
    c = R["headline"]["low_demand_30pm"]
    assert c["share_walkers_faster_under_A"] == 1.0
    assert -32 < c["diff_A_minus_B"]["t_walker"]["mean"] < -24
