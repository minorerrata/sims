"""Every number in the parking Short and its description, computed from the saved results.

    uv run python -I sim09_parking/tokens.py

Read-only: results.json and picture_run.json are never rewritten. It re-runs one case (everyone goes door first) to
find the second car park the video draws, which takes a few seconds. Exit code 1 if a value differs from the one used.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sim09_parking import model as M  # noqa: E402

BASE = "10kmh_1.2ms"


def clock(s):
    return f"{int(round(s)) // 60}:{int(round(s)) % 60:02d}"


def saved(r, pic):
    """(what, computed text, text used in the video or description), from the two saved files only."""
    head, base = r["cells"]["head"], r["base"]
    sp, all_door = head["speeds"][BASE], r["worlds"]["80_" + BASE]
    after = [e for e in pic["events_arrive_space_leave"] if pic["space1_vacated_at"] < e[0] <= pic["you_arrive"] + 1e-4]

    def trip(k, turned):
        return float(M.trip_seconds(k, turned, base["width_m"], base["drive_kmh"] / 3.6, base["walk_ms"], base["entrance_spaces"]))

    return [
        ("seed", str(r["seed"]), "10000"),
        ("car parks", f"{head['runs']:,}", "10,000"),
        ("cars parked, average", f"{head['parked']:.0f}", "80"),
        ("a closer space was empty", f"{head['closer_than_gap_empty']:.0%}", "94%"),
        ("closer by 50 spaces or more", f"{head['closer_by_at_least']['50']:.0%}", "51%"),
        ("door first, average trip", f"{sp['door_first']:.0f} s", "122 s"),
        ("first gap, average trip", f"{sp['first_gap']:.0f} s", "175 s"),
        ("door first saves (the turn that would cancel it)", f"{sp['door_saves']:.0f} s", "53 s"),
        ("everyone door first, average trip", f"{all_door['all_door_first']:.0f} s", "236 s"),
        ("saving when 3 in 4 others go door first", f"{abs(r['cells']['share75']['speeds'][BASE]['door_saves']):.0f} s", "0 s"),
        ("minutes on screen: door first, first gap, everyone door first",
         " ".join(f"{x / 60:.0f}" for x in (sp["door_first"], sp["first_gap"], all_door["all_door_first"])), "2 3 4"),
        ("picture run", f"{pic['run_number']:,}", "7,674"),
        ("its first gap and nearest space", f"{pic['first_gap']} {pic['door_first']}", "54 1"),
        ("cars that arrived while space 1 stood empty", str(len(after)), "81"),
        ("of those, cars that took space 1", str(sum(e[1] == 1 for e in after)), "0"),
        ("race in the picture run, door first", clock(trip(pic["door_first"], True)), "1:51"),
        ("race in the picture run, first gap", clock(trip(pic["first_gap"], False)), "2:52"),
    ]


def door_run():
    """The car park drawn for "if everyone does it": the lowest-numbered one with exactly 80 cars whose nearest empty
    space is the median one or within one of it."""
    occ = M.simulate(80, door_share=1.0)
    d = M.door_first(occ)
    ok = (occ.sum(1) == 80) & (np.abs(d - np.median(d)) <= 1)
    i = int(np.argmax(ok))
    assert ok[i]
    return [("car park drawn when everyone goes door first", str(i + 1), "589"),
            ("its nearest empty space", str(int(d[i])), "41")]


def main():
    r = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    pic = json.loads((HERE / "picture_run.json").read_text(encoding="utf-8"))
    rows = saved(r, pic) + door_run()
    for what, got, want in rows:
        print(f"{'ok ' if got == want else 'BAD'} {what}: {got}" + ("" if got == want else f" (used: {want})"))
    bad = sum(got != want for _, got, want in rows)
    print(f"{len(rows)} numbers, {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
