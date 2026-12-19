import json
import pathlib

import numpy as np

from sim03_plane_boarding import tokens
from sim03_plane_boarding.run import load_runs

HERE = pathlib.Path(tokens.__file__).resolve().parent
SEVEN = ("random", "blocks", "steffen", "nobags_random", "nobags_blocks", "back_to_front", "nobags_back_to_front")
R = json.loads((HERE / "results.json").read_text())


def test_pct_form_is_checked(tmp_path):
    f = tmp_path / "s.md"
    f.write_text("a {{derived.random_beats_blocks|pct}} (96%) b {{base.nope|pct}} c {{derived.swap10_penalty|pct}} (50%)",
                 encoding="utf-8")
    probs = tokens.check(R, f)
    assert "unresolved: base.nope" in probs
    assert any(x.startswith("mismatch: derived.swap10_penalty") for x in probs) and len(probs) == 2


def test_wanted_tokens_present_and_consistent():
    assert R["runs"] == 10000 and R["seed"] == 10000
    d = R["derived"]
    assert d["passengers"] == 72 and d["serial_bound_min"] == 6.0 and d["parallel_bound_s"] == 30.0
    assert d["block_size"] == 24 and d["rows_idle"] == 8
    assert R["check"]["concordant_pairs_s2"] == R["rank"]["vs_s2"]["concordant_pairs"]


def test_run1_equals_first_run_of_the_batch():
    runs = load_runs(HERE / "runs_main.npz")
    for name, key in (("random", "base|random"), ("blocks", "base|blocks"), ("steffen", "base|steffen"),
                      ("nobags_random", "nobags|random"), ("nobags_blocks", "nobags|blocks"),
                      ("back_to_front", "base|back_to_front"), ("nobags_back_to_front", "nobags|back_to_front")):
        assert R["run1"][f"{name}_board_s"] == int(runs[key]["board_s"][0])
        assert R["run1"][f"{name}_max_lifting"] == int(runs[key]["max_stowing"][0])


def test_traces_export():
    d = np.load(HERE / "traces_run1.npz")
    n = 72
    for case in SEVEN:
        pos, st = d[f"{case}_pos"], d[f"{case}_state"]
        assert pos.shape == st.shape and pos.shape[1] == n and (st[-1] == 4).all()
        assert pos.shape[0] == R["run1"][f"{case}_board_s"]           # one row per tick up to the last seat
        assert d[f"{case}_stowing"].max() == R["run1"][f"{case}_max_lifting"]
        assert sorted(d[f"{case}_order"].tolist()) == list(range(n))


def test_summary_ordering_and_pairing_are_internally_consistent():
    b = R["base"]
    for pol, s in b.items():
        assert s["p5_board_s"] <= s["median_board_s"] <= s["p95_board_s"] and s["runs"] == 10000
        assert abs(s["mean_board_min"] - s["mean_board_s"] / 60) < 1e-3
    pr = R["paired"]["random_vs_blocks"]
    assert abs(pr["mean_b_minus_a_s"] - (b["blocks"]["mean_board_s"] - b["random"]["mean_board_s"])) < 0.05
    assert abs(pr["share_a_faster"] + pr["share_tie"] + pr["share_b_faster"] - 1) < 1e-3


def test_short_tokens_and_clock_strings(tmp_path):
    d, c = R["derived"], R["clock"]
    assert d["zones"] == 3 and d["seats_per_side"] == 3 and d["policies"] == 6
    assert d["random_beats_blocks_sens_min"] <= d["random_beats_blocks"] <= d["random_beats_blocks_sens_max"] + 0.01
    assert d["steffen_over_blocks_sens_min"] <= d["steffen_over_blocks"] <= d["steffen_over_blocks_sens_max"]
    assert tokens.mmss(284.09) == "4:44" and tokens.mmss(59.6) == "1:00" and tokens.mmss(157.69) == "2:38"
    assert c == tokens.clock_block(R)
    assert c["random"] == "4:44" and c["s2_random"] == "4:44" and c["s2_blocks"] == "6:54" and c["s2_steffen"] == "3:36"
    f = tmp_path / "s.md"
    f.write_text("a {{clock.blocks}} (5:29) b {{clock.steffen}} (2:39) c {{clock.run1_random}} (4:01, run 1)", encoding="utf-8")
    probs = tokens.check(R, f)
    assert len(probs) == 1 and probs[0].startswith("mismatch: clock.steffen")


def test_pic_tokens():
    pic = R["pic"]
    assert pic == tokens.pic_block()
    assert pic["you_seat"] == 49 and pic["you_row"] == 8 and pic["you_wait_s"] == 19
    places = [pic["row_place_window"], pic["row_place_middle"], pic["row_place_aisle"]]
    assert places == [14, 38, 62]
    d = np.load(HERE / "traces_run1.npz")
    order = d["steffen_order"].tolist()
    assert [order[p - 1] for p in places] == [48, 49, 50]      # window, middle, aisle of your row
    assert len({(p - 1) // 24 for p in places}) == 3            # one in each phase: nobody boards with a neighbour


# ---- added for the long video 

# sha256 of every array of the five original trace cases, as committed before the two new cases were added (N1)
OLD_TRACE_SHA = {
    "blocks_enter_tick": "8fa3f629bfca7de7", "blocks_order": "3dc2da733ca8447d", "blocks_pos": "c22d4177401e81e2",
    "blocks_seat_tick": "2938691e5ae35144", "blocks_state": "38b02446dd76053f", "blocks_stowing": "c8748e97d246e593",
    "nobags_blocks_enter_tick": "6f3904958d6bea77", "nobags_blocks_order": "3dc2da733ca8447d",
    "nobags_blocks_pos": "124f4ae8d51be881", "nobags_blocks_seat_tick": "08864e0ef9bbd5f3",
    "nobags_blocks_state": "ff19799841b44de6", "nobags_blocks_stowing": "2b73f6b3cd6cd9f9",
    "nobags_random_enter_tick": "9dcc9830eec1ad2f", "nobags_random_order": "9110b258cc0ba089",
    "nobags_random_pos": "93f0e3bb033c8874", "nobags_random_seat_tick": "eefafd907a0dbfb8",
    "nobags_random_state": "64fb2f431122a10e", "nobags_random_stowing": "c7606d438ecce7ea",
    "random_enter_tick": "811d8a758e5aecbd", "random_order": "9110b258cc0ba089", "random_pos": "01badbebd20acc6c",
    "random_seat_tick": "ab4787e0bbd0a3ce", "random_state": "d21dc0a4f3a9b2b2", "random_stowing": "1218409145c9091b",
    "rows": "220dde27afee4d53", "seats_per_row": "23d7f42b1cdc1f0d", "seed": "8e965763e6a4bbc1",
    "steffen_enter_tick": "ec093a7275264668", "steffen_order": "0a3e1329a1e6b248", "steffen_pos": "c0aa97f95ccd6b0c",
    "steffen_seat_tick": "ecbc13551e9423d3", "steffen_state": "8e4c037cc1395034", "steffen_stowing": "b06f987fe956cd10",
}


def test_old_trace_cases_unchanged():
    import hashlib
    d = np.load(HERE / "traces_run1.npz")
    for k, h in OLD_TRACE_SHA.items():
        assert hashlib.sha256(np.ascontiguousarray(d[k]).tobytes()).hexdigest()[:16] == h, k


def test_new_trace_cases_rows():
    d = np.load(HERE / "traces_run1.npz")
    assert d["back_to_front_pos"].shape[0] == 400 and d["nobags_back_to_front_pos"].shape[0] == 165
    assert d["back_to_front_stowing"].max() == 2 and d["nobags_back_to_front_stowing"].max() == 0


def test_run1_and_clock_new_tokens():
    r1, c = R["run1"], R["clock"]
    assert (r1["back_to_front_board_s"], r1["back_to_front_board_min"], r1["back_to_front_max_lifting"]) == (400, 6.67, 2)
    assert r1["nobags_back_to_front_board_s"] == 165
    assert (c["run1_back_to_front"], c["run1_nobags_back_to_front"], c["nobags_back_to_front"]) == ("6:40", "2:45", "2:54")


def test_paired_nobags_random_vs_back_to_front():
    from sim03_plane_boarding.run import paired
    runs = load_runs(HERE / "runs_main.npz")
    p = paired(runs["nobags|random"]["board_s"], runs["nobags|back_to_front"]["board_s"])
    assert p == R["paired"]["nobags_random_vs_back_to_front"]
    assert abs(p["mean_b_minus_a_s"] - (R["nobags"]["back_to_front"]["mean_board_s"] - R["nobags"]["random"]["mean_board_s"])) < 0.01
    assert abs(p["share_a_faster"] + p["share_tie"] + p["share_b_faster"] - 1) < 1e-9
    assert (p["share_a_faster"], p["share_tie"], p["mean_b_minus_a_s"]) == (0.942, 0.0068, 23.69)


def _trace(case):
    d = np.load(HERE / "traces_run1.npz")
    return d[f"{case}_pos"].astype(int), d[f"{case}_state"].astype(int), d


def test_d12_neat_flight_facts():
    pos, st, d = _trace("back_to_front")
    order = d["back_to_front_order"]
    assert int(d["back_to_front_seat_tick"][order[0]]) == R["d12"]["first_seated_s"] == 14
    assert int(tokens.stow_of("back_to_front")[order[1]]) == R["d12"]["second_stow_s"] == 10
    aisle, working = np.isin(st, (1, 2, 3)).sum(1), np.isin(st, (2, 3)).sum(1)
    runs = tokens._runs_of((aisle == 12) & (working == 1))
    a, b = max(runs, key=lambda x: x[1] - x[0])
    assert [x for x in runs if x[1] - x[0] == b - a] == [(a, b)]                    # unique longest run
    assert (a, b) == (R["d12"]["jam_from_s"], R["d12"]["jam_to_s"]) == (11, 46)
    assert (aisle[a:b + 1] == 12).all() and (working[a:b + 1] == 1).all()
    assert (R["d12"]["jam_aisle"], R["d12"]["jam_working"], R["d12"]["jam_waiting"]) == (12, 1, 11)
    seat_rows = np.arange(72) // 6
    busy = {int(seat_rows[i]) for t in range(a, b + 1) for i in np.nonzero(np.isin(st[t], (2, 3, 4)))[0]}
    assert 12 - len(busy) == R["d12"]["jam_rows_empty"] == 11


def test_d12_count_window():
    pos, st, _ = _trace("back_to_front")
    cor = tokens.coral(pos, st).sum(1)
    f, t = R["d12"]["count_from_s"], R["d12"]["count_to_s"]
    assert (f, t) == (11, 25) and R["d12"]["jam_from_s"] <= f <= t <= R["d12"]["jam_to_s"]
    for k in range(f, t + 1):
        assert (st[k] == 2).sum() == 1 and cor[k] == 11, k
    assert not ((st[t + 1] == 2).sum() == 1 and cor[t + 1] == 11)
    assert all(cor[k] == 11 for k in range(17, 25))                                 # D4 plays rows 17-24


def test_d12_you():
    for case, tag, e, s in (("back_to_front", "neat", 66, 131), ("random", "random", 137, 154)):
        _, _, d = _trace(case)
        you = R["pic"]["you_seat"]
        assert int(d[f"{case}_enter_tick"][you]) == R["d12"][f"you_enter_s_{tag}"] == e
        assert int(d[f"{case}_seat_tick"][you]) == R["d12"][f"you_seated_s_{tag}"] == s
        assert R["d12"][f"you_aisle_s_{tag}"] == s - e
    assert R["d12"]["you_row_number"] == R["pic"]["you_row"] + 1 == 9
    pos, st, _ = _trace("back_to_front")
    y = 49
    still = [(st[t, y] == 1 and st[t - 1, y] == 1 and pos[t, y] == pos[t - 1, y]) for t in range(1, len(st))]
    best = start = run = 0
    for t, v in enumerate(still, start=1):
        run = run + 1 if v else 0
        if run > best:
            best, start = run, t - run + 1
    assert (best, start, int(pos[start, y])) == (R["d12"]["you_longest_wait_s"], R["d12"]["you_wait_from_s"],
                                                 R["d12"]["you_wait_cell"]) == (19, 94, 5)


def test_d12_random_lifting():
    _, st, _ = _trace("random")
    lift = (st == 2).sum(1)
    runs = [x for x in tokens._runs_of(lift == 3) if x[1] - x[0] >= 3]
    assert runs[0] == (R["d12"]["random_early_from_s"], R["d12"]["random_early_to_s"]) == (18, 25)
    assert R["d12"]["random_early_lifting"] == 3 and (lift[18:26] == 3).all()
    assert lift.max() == R["run1"]["random_max_lifting"] == 5
    assert int(np.argmax(lift == 5)) == R["d12"]["random_peak_s"] == 107
    assert R["d12"]["run1_gap_s"] == 400 - 241 == 159


def test_d12_all_of_them():
    """The test behind "All of them": random beat back row first in every one of the 10,000 paired flights."""
    runs = load_runs(HERE / "runs_main.npz")
    ra, nb = runs["base|random"]["board_s"], runs["base|back_to_front"]["board_s"]
    gap = nb - ra
    d, p = R["d12"], R["paired"]["random_vs_back_to_front"]
    assert (int((gap > 0).sum()), int((gap < 0).sum()), int((gap == 0).sum())) == (d["random_wins"], d["neat_wins"], d["ties"])
    assert d["random_wins"] + d["neat_wins"] + d["ties"] == R["runs"] == 10000
    assert (d["random_wins"], d["neat_wins"], d["ties"]) == (round(p["share_a_faster"] * 1e4), round(p["share_b_faster"] * 1e4),
                                                            round(p["share_tie"] * 1e4)) == (10000, 0, 0)
    assert gap.min() > 0 and (gap == gap.min()).sum() == 1
    k = int(np.argmin(gap))
    assert (int(gap[k]), k + 1, tokens.mmss(ra[k]), tokens.mmss(nb[k])) == (
        d["closest_gap_s"], d["closest_flight"], d["closest_random"], d["closest_neat"]) == (63, 8962, "5:15", "6:18")


# ---- added for the audit runs

def _first(variant, policy, n=300):
    """Re-run the first n flights of an audit case from the seed with the current model."""
    from sim03_plane_boarding.model import board
    from sim03_plane_boarding.run import AUDIT_VARIANTS, draws, draws_extra
    from sim03_plane_boarding.model import Params
    base = Params(); kw = AUDIT_VARIANTS[variant][0]
    U, G, SW = draws(base, n); EX = draws_extra(base, n)
    return board(base.with_(**kw), policy, U, G, SW, extra=EX)["board_s"]


def test_old_cases_unchanged_by_the_new_parameters():
    """Defaults of the new parameters reproduce the stored 10,000-flight arrays (first 300 flights of every policy)."""
    runs = load_runs(HERE / "runs_main.npz")
    from sim03_plane_boarding.model import POLICIES, Params, board
    from sim03_plane_boarding.run import draws
    base = Params(); U, G, SW = draws(base, 300)
    for pol in POLICIES:
        assert np.array_equal(board(base, pol, U, G, SW)["board_s"], runs[f"base|{pol}"]["board_s"][:300].astype(float)), pol
        nb = board(base.with_(mean_stow_s=0.0), pol, U, G, SW)["board_s"]
        assert np.array_equal(nb, runs[f"nobags|{pol}"]["board_s"][:300].astype(float)), pol


def test_audit_block_matches_the_runs_and_a_fresh_rerun():
    from sim03_plane_boarding.run import AUDIT_VARIANTS, paired
    A, runs = R["audit"], load_runs(HERE / "runs_audit.npz")
    assert A == tokens.audit_block()
    assert set(A) == set(AUDIT_VARIANTS) == {"base", "getup2", "bag75", "real", "slow"}
    for var, (kw, pols) in AUDIT_VARIANTS.items():
        assert A[var]["runs"] == 10000
        for pol in pols:
            t = runs[f"{var}|{pol}"]["board_s"]
            assert A[var]["mean_s"][pol] == round(float(t.mean()), 2) and A[var]["clock"][pol] == tokens.mmss(t.mean())
            assert np.array_equal(_first(var, pol), t[:300]), (var, pol)       # the stored runs are the seed's runs
    m = load_runs(HERE / "runs_main.npz")
    p = paired(m["base|random"]["board_s"], runs["base|back_to_front_ordered"]["board_s"])
    assert {k: A["base"]["paired"]["random_vs_back_to_front_ordered"][k] for k in p} == p
    assert A["base"]["clock"]["random"] == R["clock"]["random"] and A["base"]["clock"]["back_to_front"] == R["clock"]["back_to_front"]
    for var in A:
        for b in A[var]["paired"].values():
            assert abs(b["share_a_faster"] + b["share_tie"] + b["share_b_faster"] - 1) < 1e-3


def test_audit_numbers_pinned():
    A = R["audit"]
    assert A["base"]["clock"]["back_to_front_ordered"] == "5:18"
    assert A["base"]["paired"]["random_vs_back_to_front_ordered"]["share_a_faster"] == 0.8888
    assert A["getup2"]["paired"]["random_vs_back_to_front"]["share_a_faster"] == 1.0
    assert A["bag75"]["paired"]["random_vs_back_to_front"]["share_a_faster"] == 1.0
    assert A["real"]["clock"]["random"] == "9:51" and A["real"]["paired"]["random_vs_blocks"]["share_a_faster"] == 0.9802
    assert A["slow"]["paired"]["random_vs_blocks"]["share_a_faster"] == 0.4318
    assert A["slow"]["mean_s"]["blocks"] < A["slow"]["mean_s"]["random"]            # the known case where zones beat random


def test_audit_tokens_resolve_and_mismatch_is_caught(tmp_path):
    f = tmp_path / "s.md"
    f.write_text("a {{audit.base.clock.back_to_front_ordered}} (5:18) b {{audit.slow.paired.random_vs_blocks.share_a_faster}} (43.18%) "
                 "c {{audit.real.paired.random_vs_back_to_front.share_a_faster}} (100%)", encoding="utf-8")
    assert tokens.check(R, f) == []
    f.write_text("a {{audit.slow.paired.random_vs_blocks.share_a_faster}} (44%) b {{audit.slow.nope}}", encoding="utf-8")
    assert len(tokens.check(R, f)) == 2


def test_old_results_blocks_unchanged_shape():
    assert set(R["base"]) == {"random", "blocks", "back_to_front", "front_to_back", "wilma", "steffen"}
    assert "back_to_front_ordered" not in R["base"] and R["derived"]["policies"] == 6
