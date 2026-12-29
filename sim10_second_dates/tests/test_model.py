import json
from pathlib import Path

from sim10_second_dates import model

SAVED = json.loads((Path(__file__).resolve().parent.parent / "results.json").read_text(encoding="utf-8"))


def test_main_town_matches_saved_results():
    assert json.loads(json.dumps(model.run())) == SAVED["main"]


def test_numbers_in_the_video():
    m = SAVED["main"]
    assert (m["seen_again"], m["jerks_seen_again"], m["jerks_seen_again_goodlooking"]) == (5000, 266, 266)
    assert m["jerks_seen_again_plain"] == 0 and m["plain_jerks_in_town"] == 984
    assert m["goodlooking_jerks_in_town"] - m["jerks_seen_again_goodlooking"] == 750


def test_effect_goes_away_when_you_choose_at_random():
    r = model.run(rule="random")
    assert abs(r["dates_corr"]) < 0.05
    assert abs(r["jerk_rate_among_goodlooking_dates"] - r["jerk_rate_among_plain_dates"]) < 0.04
