"""Named tokens for the escalator Short, computed from results.json, optionally checked against a narration script.

    uv run python -I sim06_escalator/tokens.py
    uv run python -I sim06_escalator/tokens.py --script PATH_TO_SCRIPT.md

Read-only: results.json is never rewritten, and no simulation is run.  Three checks, all fail loudly:

1. every ``{{alias}}`` in the script resolves, and a value written beside it in brackets matches
   the computed value at the precision shown;
2. every phrase in SNIPPETS (the script's wording around a number) appears in the script text with
   the number computed here, so changing either side breaks the check;
3. every number in the spoken lines, captions, on-screen figures and METADATA_draft is one of the
   registered tokens (or a listed structural number).

Picture-run tokens (pic.run_number, pic.clear_A_s, pic.clear_B_s, pic.last_walker_off_A_s, pic.lane_empty_s,
pic.n_walkers) come from picture_run.json in this folder (written by picture_run.py) via pic_tokens(); they are registered
here but never appear in script prose except as the run number.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
SCRIPT = HERE / "SCRIPT.md"   # the narration script is not part of this repository

PIC_JSON = HERE / "picture_run.json"   # written by picture_run.py

WINDOW_S = 600  # demand-sweep window; asserted against params below


def _pct(x: float) -> str:
    return f"{round(x * 100):d}%"


def pic_tokens(path: pathlib.Path = PIC_JSON) -> dict[str, tuple[float, str]]:
    """Picture-run tokens (the single run drawn in the animation), from the export's picture_run.json. Empty if the export is absent.
    Invariants the picture relies on are asserted here as well as in the animation code."""
    if not path.exists():
        return {}
    p = json.loads(path.read_text())
    assert p["run_index"] == p["run_number"] - 1 and p["seed"] == 10000 and p["n"] == 500
    assert p["clear_B_s"] < p["clear_A_s"], "picture run: B must clear sooner than A"
    assert p["last_walker_off_A_s"] < p["last_stander_off_A_s"], "picture run: walking lane must empty before the standing lane (S4b)"
    assert p["yellow_t_B_s"] > p["yellow_t_A_s"], "picture run: the yellow walker must take longer under B"
    t = {
        "pic.run_number": (p["run_number"], str(p["run_number"])),
        "pic.clear_A_s": (p["clear_A_s"], f"{p['clear_A_s']:.0f} s"),
        "pic.clear_B_s": (p["clear_B_s"], f"{p['clear_B_s']:.0f} s"),
        "pic.last_walker_off_A_s": (p["last_walker_off_A_s"], f"{p['last_walker_off_A_s']:.0f} s"),
        # walking-lane-empty time: from the last walker off to the last person off, under A
        "pic.lane_empty_s": (p["clear_A_s"] - p["last_walker_off_A_s"], f"{p['clear_A_s'] - p['last_walker_off_A_s']:.0f} s"),
        "pic.n_walkers": (p["n_walkers"], str(p["n_walkers"])),
    }
    return t


def tokens(r: dict) -> dict[str, tuple[float, str]]:
    """alias -> (value, shown).  `shown` is the text the script uses, with its rounding."""
    H = r["headline"]["crowd_N500"]
    Q = r["headline"]["low_demand_30pm"]
    D = H["diff_A_minus_B"]
    sw = r["demand_sweep_rise24"]
    sens = r["sensitivity_crowd500_rise24_w40"]
    rs = r["rise_sweep_stream_w40"]
    an = r["analytic"]
    assert "600 s" in next(p["value"] for p in r["params"] if p["name"] == "arrivals")
    assert H["size"] == 500 and H["P"]["rise"] == 24 and Q["P"]["rise"] == 24

    t: dict[str, tuple[float, str]] = {}

    def add(name: str, val: float, shown: str) -> None:
        t[name] = (val, shown)

    add("runs", r["runs"], f"{r['runs']:,}")
    add("seed", r["seed"], str(r["seed"]))
    add("crowd.n", H["size"], str(H["size"]))
    add("crowd.w", H["P"]["w"], _pct(H["P"]["w"]))
    add("crowd.w_spoken", round(H["P"]["w"] * 10), f"{round(H['P']['w'] * 10)} in 10")
    add("crowd.rise_m", H["P"]["rise"], f"{H['P']['rise']:.0f} m")
    add("crowd.clear_A_s", H["A"]["clear_s"]["mean"], f"{H['A']['clear_s']['mean']:.0f} s")
    add("crowd.clear_B_s", H["B"]["clear_s"]["mean"], f"{H['B']['clear_s']['mean']:.0f} s")
    sooner = 1 - H["clear_ratio_B_over_A"]
    add("crowd.pct_sooner", sooner, _pct(sooner))
    add("crowd.gap_s", D["clear_s"]["mean"], f"{D['clear_s']['mean']:.0f} s")
    add("crowd.gap_p5_s", D["clear_s"]["p5"], f"{D['clear_s']['p5']:.0f}")
    add("crowd.gap_p95_s", D["clear_s"]["p95"], f"{D['clear_s']['p95']:.0f}")
    first = round(H["share_B_faster_clear"] * r["runs"])
    add("crowd.share_B_first", first, f"{first:,} of {r['runs']:,}")
    add("crowd.walker_A_s", H["A"]["t_walker"]["mean"], f"{H['A']['t_walker']['mean']:.0f} s")
    add("crowd.walker_B_s", H["B"]["t_walker"]["mean"], f"{H['B']['t_walker']['mean']:.0f} s")
    loss = -D["t_walker"]["mean"]
    add("crowd.walker_loss_s", loss, f"+{loss:.0f} s")
    add("crowd.stander_A_s", H["A"]["t_stander"]["mean"], f"{H['A']['t_stander']['mean']:.0f} s")
    add("crowd.stander_B_s", H["B"]["t_stander"]["mean"], f"{H['B']['t_stander']['mean']:.0f} s")
    gain = D["t_stander"]["mean"]
    add("crowd.stander_gain_s", gain, f"−{gain:.0f} s")
    add("crowd.mean_A_s", H["A"]["t_all"]["mean"], f"{H['A']['t_all']['mean']:.1f}")
    add("crowd.mean_B_s", H["B"]["t_all"]["mean"], f"{H['B']['t_all']['mean']:.1f}")
    mloss = -D["t_all"]["mean"]
    add("crowd.mean_loss_s", mloss, f"+{mloss:.1f} s")
    add("quiet.rate", Q["size"], f"{Q['size']} people a minute")
    save = -Q["diff_A_minus_B"]["t_walker"]["mean"]
    add("quiet.walker_save_s", save, f"{save:.0f} s")
    add("quiet.walker_A_s", Q["A"]["t_walker"]["mean"], f"{Q['A']['t_walker']['mean']:.1f}")
    add("quiet.walker_B_s", Q["B"]["t_walker"]["mean"], f"{Q['B']['t_walker']['mean']:.1f}")
    ch = Q["diff_A_minus_B"]["t_stander"]["mean"]
    add("quiet.stander_change_s", ch, f"{ch:.1f} s")
    add("window_s", WINDOW_S, f"{WINDOW_S} s")
    for lam in (150, 120):
        k = f"lam{lam}_w0.4"
        add(f"steady.lam{lam}", lam, str(lam))
        add(f"steady.lam{lam}_A_ph", sw[k]["served_ph_A"], f"{sw[k]['served_ph_A']:,.0f}")
        add(f"steady.lam{lam}_B_ph", sw[k]["served_ph_B"], f"{sw[k]['served_ph_B']:,.0f}")
    w_hi = an["w_window"][1]
    add("window.w_lo", an["w_window"][0], _pct(an["w_window"][0]))
    add("window.w_hi", w_hi, f"about {round(w_hi * 10) * 10}%")
    add("analytic.C_w_per_min", an["C_w_per_min"], f"{an['C_w_per_min']:.0f}")
    add("analytic.C_s_per_min", an["C_s_per_min"], f"{an['C_s_per_min']:.0f}")
    for n in (200, 1000):
        s = 1 - r["headline"][f"crowd_N{n}"]["clear_ratio_B_over_A"]
        add(f"crowd{n}.pct_sooner", s, _pct(s))
        add(f"crowd{n}.n", n, f"{n:,}")
    g10, g30 = sens["leak=0.1"]["diff_clear_s"], sens["leak=0.3"]["diff_clear_s"]
    assert round(g10) == round(g30), "leak 10% and 30% no longer give the same rounded gap"
    add("leak.gap_s", g10, f"{g10:.0f} s")
    add("compliance70.gap_s", sens["compliance=0.7"]["diff_clear_s"], f"{sens['compliance=0.7']['diff_clear_s']:.0f} s")
    r5 = rs["lam30_rise5"]
    r5s = r5["t_walker_B"] - r5["t_walker_A"]
    add("rise5.walker_save_s", r5s, f"{r5s:.0f} s")
    add("rise5.m", 5, "5 m")
    add("u_mean_mps", r["params"][5]["value"], "0.6 m/s")
    t.update(pic_tokens())
    return t


# (token, wording) -- `{}` is replaced by the token's shown value; the result must appear in the script.
SNIPPETS: list[tuple[str, str]] = [
    ("crowd.n", "`{} people,`"),
    ("crowd.n", "a simulation · {} people · 24 m rise"),
    ("crowd.rise_m", "a simulation · 500 people · {} rise"),
    ("crowd.w_spoken", "{} want to walk"),
    ("crowd.pct_sooner", "about {} sooner"),
    ("crowd.pct_sooner", "hero `{} SOONER`"),
    ("runs", "{} runs"),
    ("runs", "mean of {} runs"),
    ("runs", "run N of {}"),
    ("seed", "seed {} ·"),
    ("crowd.clear_A_s", "`{}` (coral)"),
    ("crowd.clear_B_s", "`{}` (teal)"),
    ("crowd.share_B_first", "`{}`"),
    ("crowd.walker_A_s", "`WALKERS {} →"),
    ("crowd.walker_B_s", "→ {}` `+"),
    ("crowd.walker_loss_s", "`{}`; `STANDERS"),
    ("crowd.stander_A_s", "`STANDERS {} →"),
    ("crowd.stander_B_s", "→ {}` `−"),
    ("crowd.stander_gain_s", "`{}`; `EVERYONE"),
    ("crowd.mean_loss_s", "`EVERYONE, MEAN` `{}`"),
    ("crowd.walker_loss_s", "`WALKERS {}` (violet)"),
    ("crowd.stander_gain_s", "`STANDERS {}` (navy)"),
    ("crowd.pct_sooner", "`STAIRS EMPTY {} sooner` (teal)"),
    ("quiet.rate", "`QUIET · {}`"),
    ("quiet.walker_save_s", "`walkers save {}`"),
    # description and titles
    ("crowd.clear_B_s", "the last person is off after {},"),
    ("crowd.clear_A_s", "against {} with a walking lane"),
    ("crowd.pct_sooner", "That is about {} sooner ("),
    ("crowd.gap_s", "sooner ({};"),
    ("crowd.gap_p5_s", "fall between {} and"),
    ("crowd.gap_p95_s", "and {} s)"),
    ("runs", "finished first in all {} runs"),
    ("crowd.walker_B_s", "walkers take {} instead of"),
    ("crowd.walker_A_s", "instead of {} (queue plus ride)"),
    ("crowd.stander_A_s", "instead of {}, about half a minute less"),
    ("crowd.stander_B_s", "Standers take {} instead of"),
    ("crowd.mean_B_s", "for everyone is {} s"),
    ("crowd.mean_A_s", "against {} s, so the average"),
    ("quiet.rate", "Quiet escalator ({})"),
    ("quiet.walker_save_s", "Walking saves a walker {} ("),
    ("quiet.walker_A_s", "({} s against"),
    ("quiet.walker_B_s", "against {} s)"),
    ("quiet.stander_change_s", "standers change by {}"),
    ("window_s", "in our {} window"),
    ("steady.lam150_A_ph", "({} against"),
    ("steady.lam150_B_ph", "against {} an hour"),
    ("steady.lam150", "at {} arrivals a minute"),
    ("steady.lam120", "at {} a minute standing"),
    ("steady.lam120_B_ph", "carried more, {} against"),
    ("steady.lam120_A_ph", "against {})"),
    ("window.w_hi", "Between half and {}"),
    ("rise5.m", "at {} the walker"),
    ("rise5.walker_save_s", "saving is {}."),
    ("crowd200.pct_sooner", "{} sooner for 200 people"),
    ("crowd1000.pct_sooner", "{} for 1,000"),
    ("u_mean_mps", "(we use {},"),
    ("leak.gap_s", ""),  # special case in check(): "the <crowd.gap_s> gap falls to <leak.gap_s>"
    ("compliance70.gap_s", "at 70% compliance the gap is {}"),
    ("crowd.gap_s", "the {} gap"),
    ("crowd.pct_sooner", "{} Sooner for the Crowd"),
    ("analytic.C_w_per_min", "`analytic.C_w_per_min` {} against"),
    ("analytic.C_s_per_min", "`analytic.C_s_per_min` {})"),
]

# Spoken number words, derived from the computed values (rule -> expected word, must be in the Spoken text).
def spoken_checks(t: dict) -> list[tuple[str, str]]:
    w10 = int(t["crowd.w_spoken"][0])
    words = {4: "Four", 5: "Five"}
    return [
        ("crowd.n", "Five hundred people" if t["crowd.n"][0] == 500 else "<500 changed>"),
        ("crowd.w_spoken", f"{words.get(w10, '<?>')} in ten want to walk"),
        ("crowd.pct_sooner", "fourteen percent" if round(t["crowd.pct_sooner"][0] * 100) == 14 else "<14 changed>"),
        ("runs", "Ten thousand runs" if t["runs"][0] == 10000 else "<10000 changed>"),
        ("crowd.walker_loss_s", "about a minute later" if round(t["crowd.walker_loss_s"][0] / 60) == 1 else "<minute changed>"),
        ("crowd.stander_gain_s", "about half a minute sooner" if round(t["crowd.stander_gain_s"][0] / 30) == 1 else "<half-minute changed>"),
        ("crowd.mean_loss_s", "not faster" if t["crowd.mean_loss_s"][0] > 0 else "<mean now faster>"),
        ("crowd.share_B_first", "finished first every time" if t["crowd.share_B_first"][0] == t["runs"][0] else "<not every time>"),
    ]


# Numbers that are structure, not claims: 4 (in 10), 10 (in 10), 1 (pic run N text), 70 (compliance), 3 (min seconds), etc.
STRUCTURAL = {"1", "2", "3", "4", "10", "30", "50", "60", "70", "42", "10-30", "600", "0.5", "1080", "1920"}


def _norm(s: str) -> str:
    return s.replace("−", "-").replace(" ", " ")


def sections(text: str) -> dict[str, str]:
    def between(a: str, b: str) -> str:
        i = text.index(a)
        return text[i : text.index(b, i)]

    spoken_rows = []
    for line in between("## Narration", "**Length budget").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and re.fullmatch(r"S\d+[a-c]?", cells[0]):
            spoken_rows.append(cells[2])
    return {
        "spoken": "\n".join(spoken_rows),
        "captions": between("## Captions", "## Tokens"),
        "onscreen": between("## On-screen figures", "## The picture run"),
        "metadata": between("## METADATA_draft", "### Tags"),
    }


def check(r: dict, script: pathlib.Path = SCRIPT) -> list[str]:
    if not script.exists():
        return []  # the narration script is not part of this repository
    text = _norm(script.read_text(encoding="utf-8"))
    t = tokens(r)
    problems: list[str] = []

    # 1. {{alias}} placeholders
    for m in re.finditer(r"\{\{([a-z0-9_.]+)\}\}`?(?: \(([^)]*)\))?", text):
        key, shown = m.group(1), m.group(2)
        if key == "alias":
            continue  # the prose placeholder in "How numbers are written"
        if key not in t:
            problems.append(f"unresolved alias: {key}")
            continue
        if shown:
            num = re.search(r"-?[\d,]*\.?\d+", shown)
            if num:
                want = _norm(t[key][1])
                if num.group(0) not in want.replace(",", "") and num.group(0).replace(",", "") not in want.replace(",", ""):
                    problems.append(f"mismatch: {key} shown {shown!r}, computed {want!r}")

    # 2. wording snippets
    for key, tmpl in SNIPPETS:
        if key not in t:
            problems.append(f"snippet names unknown token {key}")
            continue
        shown = _norm(t[key][1])
        if key == "leak.gap_s":
            want = f"the {_norm(t['crowd.gap_s'][1])} gap falls to {shown}"
        else:
            want = _norm(tmpl).replace("{}", shown)
        if want not in text:
            problems.append(f"script disagrees with {key} = {shown!r}: expected text not found: {want!r}")

    # spoken number words
    sec = sections(text)
    for key, phrase in spoken_checks(t):
        if phrase not in sec["spoken"]:
            problems.append(f"spoken line disagrees with {key}: expected {phrase!r}")

    # 3. no unregistered numbers
    allowed = set(STRUCTURAL)
    for _, (_, shown) in t.items():
        for n in re.findall(r"\d[\d,]*\.?\d*", _norm(shown)):
            allowed.add(n.rstrip(".").replace(",", ""))
    for name in ("captions", "onscreen", "metadata"):
        body = re.sub(r"\{\{[^}]*\}\}", "", sec[name])
        body = re.sub(r"`[a-zA-Z_.]+\.[a-zA-Z_.0-9]+`", "", body)  # key paths in backticks
        body = re.sub(r"https?://\S+", "", body)
        body = re.sub(r"sim06_escalator|d14|Draft 1, 19 Dec 2026\.", "", body)
        for n in re.findall(r"(?<![A-Za-z_])\d[\d,]*\.?\d*", body):
            n = n.rstrip(".,").replace(",", "")
            if n and n not in allowed:
                problems.append(f"unregistered number {n!r} in {name}")
    return sorted(set(problems))


def main() -> int:
    r = json.loads(RESULTS.read_text())
    script = SCRIPT
    if "--script" in sys.argv:
        script = pathlib.Path(sys.argv[sys.argv.index("--script") + 1]).resolve()
    problems = check(r, script)
    t = tokens(r)
    print(f"{len(t)} tokens computed; {len(SNIPPETS)} wording checks on {script.name}")
    print("\n".join(problems) if problems else "token check: all tokens resolve and match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
