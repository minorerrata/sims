import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
"""Add the derived and run-1 tokens to results.json, then check every {{token}} in the script.

    uv run python -I sim02_phantom_jam/tokens.py
    uv run python -I sim02_phantom_jam/tokens.py --script PATH_TO_SCRIPT.md

With ``--script PATH`` only that file is checked (results.json is not rewritten).

The check fails if a token does not resolve, or if the value written beside it in brackets
disagrees with results.json at the precision shown. The long script
(a draft narration script) still carries pre-run hypotheses, so it is expected to
report mismatches until it is rewritten around the real result.
"""


import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sim02_phantom_jam.model import Params, analyse, draw_uniforms, jam_members, simulate  # noqa: E402
from sim02_phantom_jam.run import SALT_MAIN, SEED, WIDTH  # noqa: E402

SCRIPT = HERE.parent / "scripts" / "03_phantom_traffic_jam.md"
S1_KMH = 20.0  # Sugiyama et al. 2008: "roughly 20 km/h"


def run1(r: dict) -> dict:
    """Run index 0 of the tap variant, recomputed from the seed (deterministic)."""
    p = Params()
    U = draw_uniforms(SEED, SALT_MAIN, 0, p.duration_s, WIDTH)[None]
    X, V = simulate(p, U, tap=True)
    Xn, Vn = simulate(p, U, tap=False)
    a, an = analyse(p, X, V), analyse(p, Xn, Vn)
    ff = r["free_flow"]
    d = lambda aa: (ff["d600"] - aa["tag_distance_cells"][0]) / ff["cells_per_s"]
    fk = float(a["front_kmh"][0])
    return {
        "run_index": 0,
        "jam_at_10": bool(a["jam_end"][0]),
        "front_speed_kmh": round(fk, 1),
        "jam_travel_km": round(fk * (p.duration_s - p.tap_start_s) / 3600, 2),
        "cars_stopped": int(a["cars_stopped_after_tap"][0]),
        "tagged_delay_s": round(float(d(a)), 1),
        "tagged_extra_delay_s": round(float(d(a) - d(an)), 1),
        "car_seconds_stopped": int(a["car_seconds_stopped"][0]),
        "first_jam_s": int(a["onset_s"][0]),
        "jam_before_tap": bool(a["jam_before_tap"][0]),
    }


PIC_BATCH = 10
PIC_SEARCH_MAX = 2000


def _variants(p: Params, U, sparse_n: int) -> dict:
    """tap / notap / sparse on the same draws, as run.py runs them (sparse keeps the brake)."""
    return {"tap": simulate(p, U, n_cars=p.cars, tap=True),
            "notap": simulate(p, U, n_cars=p.cars, tap=False),
            "sparse": simulate(p, U, n_cars=sparse_n, tap=True)}


def picture_conditions(p: Params, vs: dict) -> dict:
    """The five conditions of the narration script's 'picture run', for each run in the batch (bool arrays)."""
    a = {k: analyse(p, *vs[k]) for k in vs}
    Xt, Xn = vs["tap"][0], vs["notap"][0]
    diff_s = (Xt != Xn).any(axis=2).sum(axis=1)              # seconds (steps 0..T) where any car's cell differs
    return {"c1_tap_jam": a["tap"]["jam_end"], "c2_notap_jam": a["notap"]["jam_end"],
            "c3_jam_before_brake": a["tap"]["jam_before_tap"], "c4_sparse_no_jam": ~a["sparse"]["jam_end"],
            "c5_differ": diff_s >= 1, "diff_seconds": diff_s}


def picture_run(r: dict) -> dict:
    """Lowest run index meeting all five conditions, recomputed with run.py's per-run seeds. Never by eye."""
    p = Params()
    sparse_n = r["params"]["sparse_cars"]
    for c0 in range(0, PIC_SEARCH_MAX, PIC_BATCH):
        idx = list(range(c0, c0 + PIC_BATCH))
        U = np.stack([draw_uniforms(SEED, SALT_MAIN, i, p.duration_s, WIDTH) for i in idx])
        vs = _variants(p, U, sparse_n)
        c = picture_conditions(p, vs)
        ok = c["c1_tap_jam"] & c["c2_notap_jam"] & c["c3_jam_before_brake"] & c["c4_sparse_no_jam"] & c["c5_differ"]
        if ok.any():
            j = int(np.argmax(ok))
            return {"index": idx[j], "diff_seconds": int(c["diff_seconds"][j]),
                    "arrays": {k: (vs[k][0][j].copy(), vs[k][1][j].copy()) for k in vs}}
    raise RuntimeError("no picture run found")


def stopped_cluster_after_brake(p: Params, X, V, window: int = 15) -> dict:
    """Is there a stopped cluster (>= jam_min_cars in a row) containing the braking car or a car right behind it,
    within ``window`` seconds after the brake starts? Car i's leader is i+1, so car 0's followers are n-1, n-2, ..."""
    n = V.shape[1]
    t0 = p.tap_start_s
    best = None
    for t in range(t0 + p.tap_s, t0 + p.tap_s + window + 1):     # V[t] is the speed after step t
        stopped = (V[t] == 0)
        mem = jam_members(stopped[None], p.jam_min_cars)[0]
        near = [0] + [(n - k) % n for k in range(1, p.jam_min_cars)]  # tagged car and 3 followers
        if mem[near].any():
            best = {"second": t, "after_brake_s": t - t0, "cars_stopped": int(stopped.sum()),
                    "members": [int(i) for i in np.nonzero(mem)[0]]}
            break
    return {"found": best is not None, **(best or {})}


def pic_tokens(r: dict) -> tuple[dict, dict]:
    pr = picture_run(r)
    return {"run_number": pr["index"] + 1, "run_index": pr["index"], "diff_seconds": pr["diff_seconds"]}, pr


def export_picture(path: pathlib.Path, pr: dict, p: Params) -> None:
    """Write timespace_pic.npz. Load: ``d = np.load(path)``; keys ``{tap,notap,sparse}_{x,v}`` are int arrays
    [T+1, cars] (cell index, cells/step; row t = after t seconds; sparse has 18 cars), ``tagged_car`` is the braking car
    (0), ``brake_cell`` its cell when the brake starts, ``brake_start_s``/``brake_s``, ``run_index`` (0-based)."""
    out = {}
    for k, (X, V) in pr["arrays"].items():
        out[f"{k}_x"], out[f"{k}_v"] = X, V
    X = pr["arrays"]["tap"][0]
    out.update(tagged_car=np.int64(0), brake_cell=np.int64(X[p.tap_start_s, 0]), brake_start_s=np.int64(p.tap_start_s),
               brake_s=np.int64(p.tap_s), run_index=np.int64(pr["index"]))
    np.savez_compressed(path, **out)


def derived(r: dict) -> dict:
    p = r["params"]
    cell_kmh = p["cell_m"] / p["step_s"] * 3.6
    return {
        "front_speed_est_kmh": round(cell_kmh, 1),                                  # one car space per step
        "front_speed_est_hesitate_kmh": round((1 - p["p_hesitate"]) * cell_kmh, 1),  # compact-block erosion
        "ring_m": p["ring_m"],
        "density_per_km": p["density_per_km"],
        "vmax_kmh": p["vmax_kmh"],
        "s1_front_kmh": S1_KMH,
        "duration_min": p["duration_s"] / 60,
        "median_onset_s": round(r["tap"]["median_onset_min"] * 60),
    }


def check_block(r: dict) -> dict:
    d = r["tap"]["front_speed_mean_kmh"] - S1_KMH
    return {"front_speed_vs_s1": round(d, 1), "front_speed_abs_diff_s1_kmh": round(abs(d), 1)}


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
    r["pic"], pr = pic_tokens(r)
    export_picture(HERE / "timespace_pic.npz", pr, Params())
    r["pic"]["stopped_cluster_after_brake"] = stopped_cluster_after_brake(Params(), *pr["arrays"]["tap"])
    path.write_text(json.dumps(r, indent=1) + "\n")
    problems = check(r)
    print(json.dumps({"run1": r["run1"], "derived": r["derived"], "check": r["check"]}, indent=1))
    print("\n".join(problems) if problems else "token check: all tokens resolve and match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
