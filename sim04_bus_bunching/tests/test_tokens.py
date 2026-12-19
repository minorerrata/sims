import json
import pathlib

import numpy as np

from sim04_bus_bunching import tokens
from sim04_bus_bunching.run import load_runs

HERE = pathlib.Path(tokens.__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())


def test_pct_form_is_checked(tmp_path):
    f = tmp_path / "s.md"
    f.write_text("a {{derived.none_bunch_runs|pct}} (100%) b {{derived.nope|pct}} c {{derived.crowd_bus_share|pct}} (50%)",
                 encoding="utf-8")
    probs = tokens.check(R, f)
    assert "unresolved: derived.nope" in probs
    assert any(x.startswith("mismatch: derived.crowd_bus_share") for x in probs) and len(probs) == 2


def test_run_counts_and_seed():
    assert R["runs"] == 10000 and R["seed"] == 10000
    for case in ("none", "schedule_hold", "headway_hold", "extra_bus"):
        assert R["cases"][case]["mean_wait_s"]["n"] == 10000
    assert all(v["n"] if "n" in v else True for v in R["cases"]["none"].values())
    assert R["sensitivity"]["runs"] == 1000 and len(R["sensitivity"]["results"]) == 12


def test_run1_equals_first_run_of_the_batch():
    runs = load_runs(HERE / "runs_main.npz")
    for case in ("none", "schedule_hold", "headway_hold", "extra_bus"):
        assert abs(R["run1"][f"{case}_wait_min"] - runs[case]["mean_wait_s"][0] / 60) < 0.006
        assert abs(R["run1"][f"{case}_headway_cv"] - runs[case]["headway_cv"][0]) < 0.0006


def test_summary_is_internally_consistent_with_the_per_run_arrays():
    runs = load_runs(HERE / "runs_main.npz")
    for case in ("none", "headway_hold"):
        assert abs(runs[case]["mean_wait_s"].mean() - R["cases"][case]["mean_wait_s"]["mean"]) < 0.01
    a, b = runs["headway_hold"]["mean_wait_s"], runs["none"]["mean_wait_s"]
    assert abs((a < b).mean() - R["paired"]["headway_hold_vs_none|mean_wait_s"]["share_a_lower"]) < 1e-9
    assert R["derived"]["none_wait_min"] == round(R["cases"]["none"]["mean_wait_s"]["mean"] / 60, 2)


def test_derived_parameters_in_results_are_consistent():
    p = R["params"]
    assert p["sched_loop_min"] == 48 and p["headway_min"] == 8 and p["buses"] == 6 and p["extra_bus_buses"] == 7
    assert abs(p["tau_f_s"] * p["n_stops"] / 60 - p["free_loop_min"]) < 0.01
    assert abs(p["travel_mean_s"] + p["dwell0_s"] - p["tau_f_s"]) < 1e-9


def test_conservation_and_no_violations_in_the_full_runs():
    runs = load_runs(HERE / "runs_main.npz")
    for case, v in runs.items():
        assert (v["violations"] == 0).all()
        assert v["max_load"].max() <= R["params"]["cap"]
    assert runs["none"]["max_hold_s"].max() == 0
    assert runs["headway_hold"]["max_hold_s"].max() <= R["params"]["hold_cap_s"]
    assert runs["headway_hold"]["unboarded_meas"].max() == 0


# ---- picture tokens for the Short : run 1, chosen by rule

def test_pic_block_is_reproducible_and_matches_run1():
    P = R["pic"]
    assert tokens.pic(R) == P                                   # deterministic from the seed
    assert P["replay_wait_min"] == R["run1"]["none_wait_min"]   # the passenger-by-passenger replay gives the run's mean wait
    assert P["first_bunch_min"] == round(R["run1"]["none_t_first_bunch_min"])
    assert P["first_bunch_min"] < P["all_bunched_min"] <= 210


def test_pic_you_and_the_pack():
    P = R["pic"]
    assert P["you_board_s"] - P["you_arrive_s"] == P["you_wait_s"] or abs(P["you_board_s"] - P["you_arrive_s"] - P["you_wait_s"]) < 0.51
    assert R["params"]["warm_min"] * 60 <= P["you_arrive_s"] <= (R["params"]["warm_min"] + R["params"]["meas_min"]) * 60
    assert P["pack_size"] >= 3 and P["pack_size"] == len(P["pack_loads"]) == len(P["pack_buses"])
    assert P["pack_span_s"] <= tokens.PACK_WINDOW_S and P["pack_buses"][0] == P["you_bus"]
    assert P["pack_loads"][0] == P["you_bus_load"] <= R["params"]["cap"]
    assert P["pack_followers_load"] == sum(P["pack_loads"][1:])
    assert P["you_missed_by_s"] >= 0
    assert R["clock"]["you_wait"] == tokens.mmss(P["you_wait_s"])


def test_pic_mechanism_and_the_other_cases():
    P = R["pic"]
    assert P["mech_stop"] == P["you_stop"] and P["mech_lead_start_s"] < P["mech_follow_start_s"] < P["first_bunch_min"] * 60
    assert P["mech_lead_board"] > P["mech_follow_board"] and P["mech_lead_stop_s"] > P["mech_follow_stop_s"]
    assert P["mech_lead_gap_min"] > P["mech_follow_gap_min"]
    assert P["hold_min_gap_stops"] > P["bunch_gap_stops"]       # the held run 1 never has a bunch
    assert P["hold_longest_stop"] in P["hold_checkpoints"] and len(P["hold_checkpoints"]) == R["params"]["timepoints"]
    assert len(P["extra_gaps_at_3h"]) == R["params"]["extra_bus_buses"]
    assert P["grid_all_bunched"] and P["grid_runs"] == tokens.GRID_RUNS
    assert P["grid_first_bunch_min_lo"] == P["first_bunch_min"]  # run 1 is the earliest of the 35 (stated in the description)


def test_derived_additions_for_the_short():
    d, c = R["derived"], R["cases"]
    assert d["extra_vs_none_s"] == round(c["none"]["mean_wait_s"]["mean"] - c["extra_bus"]["mean_wait_s"]["mean"], 1)
    assert d["wait_cut_min_headway"] == round((c["none"]["mean_wait_s"]["mean"] - c["headway_hold"]["mean_wait_s"]["mean"]) / 60, 2)
    assert d["fleet_increase_pct"] == 16.7 and d["headway_mean_hold_s"] == round(c["headway_hold"]["mean_hold_s_tp"]["mean"])


def test_pic_recap_rings_and_clocks():
    P, C = R["pic"], R["clock"]
    assert P["all_bunched_pairs"] * 2 == R["params"]["buses"]            # at that minute the six buses run as three pairs
    assert P["recap_bunched_buses_extra_bus"] >= 2 and P["recap_bunched_buses_headway_hold"] == 0
    assert C["hold_target"] == "7:36" and C["you_arrive"] == "2:52" and C["first_bunch"] == "0:37"
    assert R["derived"]["sens_settings"] == 12 and R["derived"]["sens_same_wait_order"] is True


def test_round1_picture_tokens():
    P, d = R["pic"], R["derived"]
    assert P["mech_window_end_s"] == P["first_bunch_min"] * 60 and P["mech_window_end_s"] - P["mech_window_start_s"] == tokens.MECH_WINDOW_S
    assert P["mech_lead_picked"] > P["mech_follow_picked"] >= 0
    assert P["mech_gap_start_stops"] > P["bunch_gap_stops"] > P["mech_gap_end_stops"]
    assert P["lapse_end_bunched_buses"] == R["params"]["buses"]          # at the end of the first time-lapse all six are in pairs
    assert abs(P["hold_release_s"] - P["hold_ahead_left_s"] - R["params"]["hold_target_min"] * 60) < 0.11
    assert P["hold_gap_release_stops"] > P["hold_gap_arrive_stops"] > P["bunch_gap_stops"]
    assert d["extra_wait_cut_pct"] == round(100 * d["extra_vs_none_s"] / R["cases"]["none"]["mean_wait_s"]["mean"], 1)
    assert 0 < d["loop_slower_pct"] < 10


def test_round2_race_counter():
    P = R["pic"]
    assert P["recap_bunched_buses_none"] == R["params"]["buses"] and P["recap_bunched_buses_headway_hold"] == 0
