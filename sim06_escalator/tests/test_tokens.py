import json
import pathlib

import pytest

from sim06_escalator import tokens as T

R = json.loads(T.RESULTS.read_text())
SCRIPT_TEXT = T.SCRIPT.read_text(encoding="utf-8") if T.SCRIPT.exists() else None


def run_check(tmp_path, text):
    p = tmp_path / "SCRIPT.md"
    p.write_text(text, encoding="utf-8")
    return T.check(R, p)


def test_token_values_match_results():
    t = T.tokens(R)
    assert t["crowd.pct_sooner"][1] == "14%" and t["crowd.walker_loss_s"][1] == "+64 s"
    assert t["crowd.stander_gain_s"][1] == "−28 s" and t["crowd.mean_loss_s"][1] == "+8.5 s"
    assert t["crowd.share_B_first"][1] == "10,000 of 10,000"
    assert t["steady.lam150_A_ph"][1] == "6,129" and t["rise5.walker_save_s"][1] == "6 s"


@pytest.mark.skipif(SCRIPT_TEXT is None, reason="SCRIPT.md not present")
def test_script_agrees_with_results(tmp_path):
    assert run_check(tmp_path, SCRIPT_TEXT) == []


@pytest.mark.skipif(SCRIPT_TEXT is None, reason="SCRIPT.md not present")
@pytest.mark.parametrize("old,new", [
    ("about 14% sooner", "about 15% sooner"),
    ("Four in ten want", "Three in ten want"),
    ("`+64 s`", "`+65 s`"),
    ("(38.6 s against", "(39.6 s against"),
    ("Standing finished first every time", "Standing finished first most times"),
    ("walkers take 205 s instead of 141 s", "walkers take 205 s instead of 151 s"),
])
def test_wrong_number_or_word_fails_loudly(tmp_path, old, new):
    assert old in SCRIPT_TEXT
    assert run_check(tmp_path, SCRIPT_TEXT.replace(old, new)) != []


@pytest.mark.skipif(SCRIPT_TEXT is None, reason="SCRIPT.md not present")
def test_unregistered_number_fails(tmp_path):
    bad = SCRIPT_TEXT.replace("nobody queues. Walking", "nobody queues, 77 times. Walking", 1)
    assert any("77" in p for p in run_check(tmp_path, bad))


def test_picture_run_tokens():
    t = T.pic_tokens()
    if not T.PIC_JSON.exists():
        pytest.skip("picture_run.json not exported")
    assert t["pic.run_number"][0] == 5
    assert t["pic.clear_B_s"][0] < t["pic.clear_A_s"][0]
    assert t["pic.lane_empty_s"][0] > 0 and t["pic.last_walker_off_A_s"][0] < t["pic.clear_A_s"][0]


def test_picture_run_assertions_fail_loudly(tmp_path):
    import json as _j
    p = _j.loads(T.PIC_JSON.read_text())
    p["last_walker_off_A_s"] = p["last_stander_off_A_s"] + 1
    q = tmp_path / "picture_run.json"
    q.write_text(_j.dumps(p))
    with pytest.raises(AssertionError):
        T.pic_tokens(q)
