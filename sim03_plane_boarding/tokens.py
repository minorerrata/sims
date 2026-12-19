import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
"""Add the derived and run-1 tokens to results.json, then check every {{token}} in the script.

    uv run python -I sim03_plane_boarding/tokens.py
    uv run python -I sim03_plane_boarding/tokens.py --script PATH_TO_SCRIPT.md

With ``--script PATH`` only that file is checked (results.json is not rewritten).

The check fails if a token does not resolve, or if the value written beside it in brackets disagrees with
results.json at the precision shown. The draft script (a draft narration script) carries pre-run hypotheses
and flat keys such as ``blocks.mean_board_min`` (the results are under ``base.blocks``), so it is expected to report
problems until it is rewritten around the real result.
"""

import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sim03_plane_boarding.model import Params, board  # noqa: E402
from sim03_plane_boarding.run import SEED, draws  # noqa: E402

SCRIPT = HERE.parent / "scripts" / "02_plane_boarding.md"


def run1(r: dict) -> dict:
    """Run index 0 of five cases, recomputed from the seed (deterministic)."""
    base = Params()
    U, G, SW = draws(base, 1)
    out = {"run_index": 0}
    for name, pol, p in (("random", "random", base), ("blocks", "blocks", base), ("steffen", "steffen", base),
                         ("nobags_random", "random", base.with_(mean_stow_s=0.0)),
                         ("nobags_blocks", "blocks", base.with_(mean_stow_s=0.0)),
                         # added for the long video 
                         ("back_to_front", "back_to_front", base),
                         ("nobags_back_to_front", "back_to_front", base.with_(mean_stow_s=0.0))):
        res = board(p, pol, U, G, SW)
        out[f"{name}_board_s"] = int(res["board_s"][0])
        out[f"{name}_board_min"] = round(float(res["board_s"][0]) / 60, 2)
        out[f"{name}_max_lifting"] = int(res["max_stowing"][0])
    return out


def derived(r: dict) -> dict:
    p, b = r["params"], r["base"]
    est = r["estimate"]
    return {
        "passengers": p["passengers"],
        "serial_bound_min": est["serial_bound_min"], "parallel_bound_s": est["parallel_bound_s"],
        "block_size": p["block_rows"] * p["seats_per_row"], "rows_idle": p["rows"] - p["block_rows"],
        "random_beats_blocks": r["paired"]["random_vs_blocks"]["share_a_faster"],
        "random_saving": round(1 - b["random"]["mean_board_s"] / b["blocks"]["mean_board_s"], 4),
        "wilma_saving_s": round(b["random"]["mean_board_s"] - b["wilma"]["mean_board_s"], 1),
        "nobags_gap_pct": r["nobags_gap"]["nobags_blocks_over_random_pct"],
        "base_gap_pct": r["nobags_gap"]["base_blocks_over_random_pct"],
        "swap10_penalty": round(r["swap10_penalty"]["steffen_pct"] / 100, 4),
        "steffen_over_blocks": r["scaling"]["steffen_over_blocks_12"],
        "blocks_over_steffen_12": r["scaling"]["blocks_over_steffen_12"],
        "blocks_over_steffen_30": r["scaling"]["blocks_over_steffen_30"],
        # added for the Short 
        "zones": p["rows"] // p["block_rows"], "seats_per_side": p["seats_per_row"] // 2,
        "policies": len(b),
        "random_beats_blocks_sens_min": min(x["random_beats_blocks"] for x in r["sensitivity"]["results"].values()),
        "random_beats_blocks_sens_max": max(x["random_beats_blocks"] for x in r["sensitivity"]["results"].values()),
        "steffen_over_blocks_sens_min": min(x["steffen_over_blocks"] for x in r["sensitivity"]["results"].values()),
        "steffen_over_blocks_sens_max": max(x["steffen_over_blocks"] for x in r["sensitivity"]["results"].values()),
        "steffen_over_blocks_s2": round(r["rank"]["s2_measured_s"]["steffen"] / r["rank"]["s2_measured_s"]["blocks"], 2),
        "steffen_over_blocks_shuffle2": r["sensitivity"]["results"]["shuffle_2"]["steffen_over_blocks"],
        "swap10_steffen_faster_than_random": round(-r["swap10_penalty"]["steffen_swap10_vs_random_mean_pct"] / 100, 4),
    }


def mmss(seconds: float) -> str:
    """Whole seconds as m:ss (rounded to the nearest second)."""
    s = int(round(float(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def clock_block(r: dict) -> dict:
    """m:ss strings for the screen: mean board time per policy, run 1 of the traced cases, and [S2]'s measured times."""
    out = {pol: mmss(v["mean_board_s"]) for pol, v in r["base"].items()}
    out.update({f"nobags_{pol}": mmss(r["nobags"][pol]["mean_board_s"]) for pol in ("random", "blocks", "back_to_front")})
    out.update({f"run1_{k[:-len('_board_s')]}": mmss(v) for k, v in r["run1"].items() if k.endswith("_board_s")})
    out.update({f"s2_{pol}": mmss(v) for pol, v in r["rank"]["s2_measured_s"].items()})
    return out


def check_block(r: dict) -> dict:
    s2 = r["rank"]["vs_s2"]
    return {"rank_match": s2["exact_match"], "concordant_pairs_s2": s2["concordant_pairs"],
            "rank_match_s1": r["rank"]["vs_s1"]["exact_match"],
            "random_s_vs_s2": round(r["base"]["random"]["mean_board_s"] - r["rank"]["s2_measured_s"]["random"], 1),
            "blocks_s_vs_s2": round(r["base"]["blocks"]["mean_board_s"] - r["rank"]["s2_measured_s"]["blocks"], 1),
            "steffen_s_vs_s2": round(r["base"]["steffen"]["mean_board_s"] - r["rank"]["s2_measured_s"]["steffen"], 1)}


def pic_block() -> dict:
    """Run-1 picture facts for the Short, from traces_run1.npz: "you" by rule (longest unbroken standstill in the
    aisle in the zones run, lowest seat id on a tie) and the 1-based places of your row's three seats in the
    windows-first queue."""
    d = np.load(HERE / "traces_run1.npz")
    pos, st = d["blocks_pos"], d["blocks_state"]
    still = (st[1:] == 1) & (st[:-1] == 1) & (pos[1:] == pos[:-1])          # [T-1, N]
    best = np.zeros(still.shape[1], int); run = np.zeros(still.shape[1], int)
    for t in range(still.shape[0]):
        run = np.where(still[t], run + 1, 0); best = np.maximum(best, run)
    you = int(np.argmax(best))                                             # argmax returns the lowest id on a tie
    spr = int(d["seats_per_row"]); row, col = divmod(you, spr); half = spr // 2
    side = range(row * spr, row * spr + half) if col < half else range(row * spr + spr - 1, row * spr + half - 1, -1)
    order = d["steffen_order"].tolist()                                    # side: window, middle, aisle
    w, m, a = (order.index(x) + 1 for x in side)
    return {"you_seat": you, "you_row": row, "you_wait_s": int(best[you]),
            "row_place_window": w, "row_place_middle": m, "row_place_aisle": a}


def _runs_of(mask):
    """[(first, last)] of the unbroken True runs in a 1-D bool array."""
    out, a = [], None
    for t, v in enumerate(list(mask) + [False]):
        if v and a is None:
            a = t
        elif not v and a is not None:
            out.append((a, t - 1)); a = None
    return out


def coral(pos, st):
    """[T, N] bool: the picture's red token: in the aisle in state 1 or 3 and on the same aisle cell as the trace row
    before OR after (the D7 cabin's ``fx.hook`` form of ``_tok_color``). The strict before-only form blinks the whole
    queue cream for one row whenever the stower sits and the queue shuffles up one cell (rows 13 and 23 of the neat
    trace), which is a step, not a release; the hook form keeps a waiting queue red through it."""
    c = np.zeros(st.shape, bool)
    same = np.zeros(st.shape, bool)
    same[1:] |= np.isin(st[:-1], (1, 2, 3)) & (pos[1:] == pos[:-1])
    same[:-1] |= np.isin(st[1:], (1, 2, 3)) & (pos[1:] == pos[:-1])
    c = np.isin(st, (1, 3)) & same
    return c


def longest_still(pos, st, i):
    """Longest unbroken standstill of passenger i (the rule of pic_block): (length, first row, aisle cell)."""
    still = (st[1:, i] == 1) & (st[:-1, i] == 1) & (pos[1:, i] == pos[:-1, i])
    runs = _runs_of(still)
    a, b = max(runs, key=lambda x: (x[1] - x[0], -x[0]))
    return b - a + 1, a + 1, int(pos[a + 1, i])


def stow_of(case: str):
    """Whole-second stow time of each seat id in run 1 of a case (same draws as the traces)."""
    from sim03_plane_boarding.model import stow_ticks
    base = Params()
    p = base.with_(mean_stow_s=0.0) if case.startswith("nobags") else base
    _, G, _ = draws(base, 1)
    return stow_ticks(p, G)[0]


def d12_block(r: dict) -> dict:
    """Picture facts for the long video : run 1 (run index 0) of
    the neat order (back_to_front) and of random, from traces_run1.npz; and the flight-by-flight count of random
    against back_to_front over the 10,000 paired flights of runs_main.npz."""
    d = np.load(HERE / "traces_run1.npz")
    out = {}
    you = r["pic"]["you_seat"]
    spr = int(d["seats_per_row"]); rows = int(d["rows"])
    pos, st = d["back_to_front_pos"].astype(int), d["back_to_front_state"].astype(int)
    order, seat, ent = d["back_to_front_order"], d["back_to_front_seat_tick"], d["back_to_front_enter_tick"]
    out["first_seated_s"] = int(seat[order[0]])
    out["second_stow_s"] = int(stow_of("back_to_front")[order[1]])
    aisle = np.isin(st, (1, 2, 3)).sum(1); working = np.isin(st, (2, 3)).sum(1)
    jams = _runs_of((aisle == 12) & (working == 1))
    a, b = max(jams, key=lambda x: (x[1] - x[0], -x[0]))
    out.update({"jam_from_s": a, "jam_to_s": b, "jam_aisle": 12, "jam_working": 1, "jam_waiting": 11})
    busy = np.zeros(rows, bool)
    for t in range(a, b + 1):
        for i in np.nonzero(np.isin(st[t], (2, 3, 4)))[0]:
            busy[i // spr] = True
    out["jam_rows_empty"] = int((~busy).sum())
    cor = coral(pos, st).sum(1)
    sub = _runs_of(np.array([(np.sum(st[t] == 2) == 1) and cor[t] == 11 if a <= t <= b else False for t in range(len(st))]))
    out["count_from_s"], out["count_to_s"] = sub[0]
    out["you_row_number"] = r["pic"]["you_row"] + 1
    for case, tag in (("back_to_front", "neat"), ("random", "random")):
        e, s_ = int(d[f"{case}_enter_tick"][you]), int(d[f"{case}_seat_tick"][you])
        out.update({f"you_enter_s_{tag}": e, f"you_seated_s_{tag}": s_, f"you_aisle_s_{tag}": s_ - e})
    n, t0, cell = longest_still(pos, st, you)
    out.update({"you_longest_wait_s": n, "you_wait_from_s": t0, "you_wait_cell": cell})
    rst = d["random_state"].astype(int)
    lift = (rst == 2).sum(1)
    early = [x for x in _runs_of(lift == 3) if x[1] - x[0] + 1 >= 4][0]
    out.update({"random_early_lifting": 3, "random_early_from_s": early[0], "random_early_to_s": early[1]})
    out["random_peak_s"] = int(np.nonzero(lift == r["run1"]["random_max_lifting"])[0][0])
    out["run1_gap_s"] = r["run1"]["back_to_front_board_s"] - r["run1"]["random_board_s"]
    m = np.load(HERE / "runs_main.npz")
    ra, nb = m["base|random|board_s"].astype(float), m["base|back_to_front|board_s"].astype(float)
    gap = nb - ra
    k = int(np.argmin(gap))
    out.update({"random_wins": int((gap > 0).sum()), "neat_wins": int((gap < 0).sum()), "ties": int((gap == 0).sum()),
                "closest_gap_s": int(round(gap[k])), "closest_flight": k + 1,
                "closest_random": mmss(ra[k]), "closest_neat": mmss(nb[k])})
    return out


AUDIT_PAIRS = (("random", "back_to_front"), ("random", "blocks"), ("random", "back_to_front_ordered"),
               ("steffen", "random"), ("steffen", "back_to_front"))


def audit_block(runs: dict | None = None) -> dict:
    """audit runs (``runs_audit.npz``, stage ``audit`` of run.py).
    Per variant: ``mean_s`` and ``clock`` (m:ss) per policy, and ``paired.<a>_vs_<b>`` blocks (share a faster, tie,
    b faster, mean b - a, closest flight = smallest b - a, in seconds) for the pairs of AUDIT_PAIRS present."""
    from sim03_plane_boarding.run import AUDIT_VARIANTS, load_runs, paired
    runs = runs or load_runs(HERE / "runs_audit.npz")
    main_pols = ("random", "blocks", "back_to_front", "front_to_back", "wilma", "steffen")
    out = {}
    for var in AUDIT_VARIANTS:
        t = {k.split("|")[1]: v["board_s"] for k, v in runs.items() if k.startswith(var + "|")}
        if var == "base":      # the six old policies come from runs_main.npz (same draws), only the new order is in the audit file
            main = load_runs(HERE / "runs_main.npz")
            t.update({p: main[f"base|{p}"]["board_s"] for p in main_pols if f"base|{p}" in main})
        blk = {"runs": int(next(iter(t.values())).size),
               "mean_s": {p: round(float(v.mean()), 2) for p, v in t.items()},
               "clock": {p: mmss(v.mean()) for p, v in t.items()}, "paired": {}}
        for a, b in AUDIT_PAIRS:
            if a in t and b in t:
                x = paired(t[a], t[b])
                x["closest_gap_s"] = int(round(float((t[b] - t[a]).min())))
                blk["paired"][f"{a}_vs_{b}"] = x
        out[var] = blk
    return out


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
    r["derived"] = derived(r)
    r["check"] = check_block(r)
    r["clock"] = clock_block(r)
    r["pic"] = pic_block()
    # added for the long video : one paired block (also in run.assemble) and the d12 facts
    from sim03_plane_boarding.run import load_runs, paired
    m = load_runs(HERE / "runs_main.npz")
    r["paired"]["nobags_random_vs_back_to_front"] = paired(m["nobags|random"]["board_s"], m["nobags|back_to_front"]["board_s"])
    r["d12"] = d12_block(r)
    if (HERE / "runs_audit.npz").exists():      # audit runs (stage "audit"): a new block, nothing existing changes
        r["audit"] = audit_block()
    path.write_text(json.dumps(r, indent=1) + "\n")
    problems = check(r)
    print(json.dumps({"run1": r["run1"], "derived": r["derived"], "check": r["check"]}, indent=1))
    print("\n".join(problems[:10]) if problems else "token check: all tokens resolve and match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
