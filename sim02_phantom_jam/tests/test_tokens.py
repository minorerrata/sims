import json
import pathlib

import numpy as np

from sim02_phantom_jam import tokens
from sim02_phantom_jam.model import Params

HERE = pathlib.Path(tokens.__file__).resolve().parent
R = json.loads((HERE / "results.json").read_text())


def test_pct_form_is_checked(tmp_path):
    f = tmp_path / "s.md"
    f.write_text("a {{tap.share_jam_at_10|pct}} (62%) b {{tap.nope|pct}} c {{notap.share_jam_at_10|pct}} (10%)", encoding="utf-8")
    probs = tokens.check(R, f)
    assert "unresolved: tap.nope" in probs
    assert any(x.startswith("mismatch: notap.share_jam_at_10") for x in probs)
    assert len(probs) == 2


def test_wanted_tokens_present():
    assert R["derived"]["duration_min"] == 10 and R["derived"]["median_onset_s"] == 34
    assert R["pic"]["run_number"] == R["pic"]["run_index"] + 1


def test_picture_run_is_lowest_meeting_all_five():
    p = Params()
    idx = R["pic"]["run_index"]
    from sim02_phantom_jam.model import draw_uniforms
    from sim02_phantom_jam.run import SALT_MAIN, SEED, WIDTH
    U = np.stack([draw_uniforms(SEED, SALT_MAIN, i, p.duration_s, WIDTH) for i in range(idx + 1)])
    c = tokens.picture_conditions(p, tokens._variants(p, U, R["params"]["sparse_cars"]))
    ok = c["c1_tap_jam"] & c["c2_notap_jam"] & c["c3_jam_before_brake"] & c["c4_sparse_no_jam"] & c["c5_differ"]
    assert ok[idx] and not ok[:idx].any()
    assert int(c["diff_seconds"][idx]) == R["pic"]["diff_seconds"]


def test_picture_export_and_jam_behind_brake():
    d = np.load(HERE / "timespace_pic.npz")
    assert int(d["run_index"]) == R["pic"]["run_index"] and int(d["tagged_car"]) == 0
    assert d["tap_x"].shape == (601, 30) and d["sparse_x"].shape == (601, 18)
    p = Params()
    assert int(d["brake_cell"]) == int(d["tap_x"][p.tap_start_s, 0])
    cl = tokens.stopped_cluster_after_brake(p, d["tap_x"], d["tap_v"])
    assert cl["found"] and cl["after_brake_s"] <= 5
    assert {0, 29} <= set(cl["members"])      # the braker and the car right behind it are in a stopped cluster
