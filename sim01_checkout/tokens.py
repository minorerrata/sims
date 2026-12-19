"""Add the derived and run-1 tokens to results.json, then check every {{token}} in the script.

    uv run python -I sim01_checkout/tokens.py
    uv run python -I sim01_checkout/tokens.py --script PATH_TO_SCRIPT.md

With ``--script PATH`` only that file is checked (results.json is not rewritten).

The check fails if a token in a draft narration script does not resolve, or if the
value written beside it in brackets disagrees with results.json at the precision shown.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sim01_checkout.model import POLICIES, Params, draw_customers, erlang_c_wait, simulate  # noqa: E402
from sim01_checkout.run import SEED, TAG_TIME  # noqa: E402

SCRIPT = HERE.parent / "scripts" / "01_checkout_queues.md"


def run1() -> dict:
    p = Params()
    root = np.random.default_rng(SEED)
    cust_seed, *pol_seeds = root.integers(0, 2**63, size=1 + len(POLICIES))  # run index 0
    a, s = draw_customers(p, np.random.default_rng(cust_seed))
    tag = int(np.searchsorted(a, TAG_TIME))
    runs = {k: simulate(k, a, s, p.tills, np.random.default_rng(ps)) for k, ps in zip(POLICIES, pol_seeds)}
    sh = runs["shortest"]
    my_till = sh.till[tag]
    ahead = [i for i in range(tag) if sh.till[i] == my_till and sh.start[i] + s[i] > a[tag]]
    directly_ahead = max(ahead, key=lambda i: sh.start[i])
    shared = runs["shared"]
    return {
        "run_index": 0,
        "tag_index": tag,
        "tag_minute": TAG_TIME,
        "your_service_s": round(float(s[tag] * 60)),
        "neighbour_gap_s": round(float((a[tag + 1] - a[tag]) * 60)),
        "neighbour_wait_min": round(float(sh.wait[tag + 1]), 2),
        "big_basket_min": round(float(s[directly_ahead]), 2),
        "shortest_wait_min": round(float(sh.wait[tag]), 2),
        "shortest_overtook_you": int(sum(1 for i in range(tag + 1, a.size) if sh.start[i] < sh.start[tag])),
        "shared_ahead_of_you": int(sum(1 for i in range(tag) if shared.start[i] > a[tag])),
        "shared_wait_min": round(float(shared.wait[tag]), 2),
        "random_wait_min": round(float(runs["random"].wait[tag]), 2),
        "jockey_wait_min": round(float(runs["jockey"].wait[tag]), 2),
    }


def derived(r: dict) -> dict:
    p, pol = r["params"], r["policies"]
    rho = p["utilisation"]
    mm1 = rho / (1 - rho) * p["mean_service"]
    erl = erlang_c_wait(p["tills"], p["arrival_rate_per_min"], p["mean_service"])
    pts = r["sweep"]["points"]
    return {
        "capacity_per_min": round(p["tills"] / p["mean_service"], 3),
        "mm1_wait_min": round(mm1, 2),
        "erlang_c_wait_min": round(erl, 2),
        "mm1_over_erlang": round(mm1 / erl, 1),
        "shortest_minus_shared_s": round((pol["shortest"]["mean_wait_min"] - pol["shared"]["mean_wait_min"]) * 60),
        "jockey_threshold": 2,
        "switching_saving": round(1 - pol["jockey"]["mean_wait_min"] / pol["shortest"]["mean_wait_min"], 3),
        "sweep_max_mean_gap_s": round(max(abs(q["jockey_mean"] - q["shared_mean"]) for q in pts) * 60, 1),
        "long_wait_min": 10,
    }


def lookup(r: dict, key: str):
    aliases = {"hist.bin_width_min": lambda: r["tagged_histogram"]["bin_edges_min"][1]}
    if key in aliases:
        return aliases[key]()
    parts = key.split(".")
    if parts[0] == "sweep" and len(parts) == 3:
        vals = [q["value"] for q in r["sweep"]["points"] if q["vary"] == parts[1]]
        return {"min": min(vals), "max": max(vals)}[parts[2]]
    node = r["policies"] if parts[0] in POLICIES else r
    for part in parts:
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
            continue  # template placeholders in the notes, not narration
        try:
            val = lookup(r, key)
        except (KeyError, TypeError):
            problems.append(f"unresolved: {key}")
            continue
        if shown:
            num = re.search(r"-?[\d,]*\.?\d+", shown)
            if num and isinstance(val, (int, float)):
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
    r["run1"] = run1()
    r["derived"] = derived(r)
    path.write_text(json.dumps(r, indent=1) + "\n")
    problems = check(r)
    print(json.dumps({"run1": r["run1"], "derived": r["derived"]}, indent=1))
    print("\n".join(problems) if problems else "token check: all tokens resolve and match")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
