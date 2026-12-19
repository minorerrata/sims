"""Run episode 1: 10,000 simulated shifts per queue policy, plus a sensitivity sweep.

Writes ``results.json`` next to this file: the single source of every number used in
the script. Re-running with the same seed reproduces it exactly.

    uv run python sim01_checkout/run.py [--runs 10000] [--sweep-runs 1000]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim01_checkout.model import POLICIES, Params, draw_customers, simulate  # noqa: E402

SEED = 10_000
HERE = pathlib.Path(__file__).resolve().parent
TAG_TIME = 60.0  # "you" are the first customer to arrive after minute 60


def run_policy_set(p: Params, runs: int, seed: int, keep_tagged: bool = True) -> dict:
    """Same customers (arrivals and baskets) for every policy in each run: a paired comparison."""
    root = np.random.default_rng(seed)
    out = {k: {"waits": [], "tagged": [], "tagged_overtaken": [], "overtaken": []} for k in POLICIES}
    for _ in range(runs):
        cust_seed, *pol_seeds = root.integers(0, 2**63, size=1 + len(POLICIES))
        a, s = draw_customers(p, np.random.default_rng(cust_seed))
        tag = int(np.searchsorted(a, TAG_TIME))
        keep = a >= p.warmup
        for k, ps in zip(POLICIES, pol_seeds):
            r = simulate(k, a, s, p.tills, np.random.default_rng(ps))
            w, ov = r.wait, r.overtaken()
            out[k]["waits"].append(w[keep])
            out[k]["overtaken"].append(ov[keep])
            if keep_tagged and tag < a.size:
                out[k]["tagged"].append(w[tag])
                out[k]["tagged_overtaken"].append(ov[tag])
    return out


def summarise(raw: dict) -> dict:
    res = {}
    for k, d in raw.items():
        w = np.concatenate(d["waits"])
        tw = np.array(d["tagged"])
        res[k] = {
            "customers": int(w.size),
            "mean_wait_min": round(float(w.mean()), 3),
            "median_wait_min": round(float(np.median(w)), 3),
            "p90_wait_min": round(float(np.percentile(w, 90)), 3),
            "p99_wait_min": round(float(np.percentile(w, 99)), 3),
            "share_wait_over_10_min": round(float((w > 10).mean()), 4),
            "share_no_wait": round(float((w < 1e-9).mean()), 4),
            "share_overtaken": round(float(np.concatenate(d["overtaken"]).mean()), 4),
            "tagged_runs": int(tw.size),
            "tagged_mean_wait_min": round(float(tw.mean()), 3),
            "tagged_p90_wait_min": round(float(np.percentile(tw, 90)), 3),
            "tagged_worst_wait_min": round(float(tw.max()), 3),
            "tagged_share_overtaken": round(float(np.mean(d["tagged_overtaken"])), 4),
        }
    return res


def histogram(raw: dict, bin_width: float = 0.5, top: float = 20.0) -> dict:
    edges = np.arange(0, top + bin_width, bin_width)
    h = {"bin_edges_min": edges.tolist()}
    for k, d in raw.items():
        tw = np.array(d["tagged"])
        counts, _ = np.histogram(np.clip(tw, 0, top - 1e-9), edges)
        h[k] = counts.tolist()
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10_000)
    ap.add_argument("--sweep-runs", type=int, default=1_000)
    args = ap.parse_args()
    t0 = time.time()

    base = Params()
    raw = run_policy_set(base, args.runs, SEED)
    results = {
        "seed": SEED,
        "runs": args.runs,
        "params": {**base.__dict__, "arrival_rate_per_min": round(base.arrival_rate, 4)},
        "tagged_customer": f"first arrival after minute {TAG_TIME:g} of each run",
        "policies": summarise(raw),
        "tagged_histogram": histogram(raw),
    }

    sweep = []
    for name, field, values in [
        ("utilisation", "utilisation", [0.7, 0.8, 0.9, 0.95]),
        ("basket_variability_cv", "cv_service", [0.5, 1.0, 1.5]),
        ("tills", "tills", [3, 5, 8]),
    ]:
        for v in values:
            p = Params(**{**base.__dict__, field: v})
            s = summarise(run_policy_set(p, args.sweep_runs, SEED + 1, keep_tagged=True))
            sweep.append({
                "vary": name,
                "value": v,
                **{f"{k}_mean": s[k]["mean_wait_min"] for k in POLICIES},
                **{f"{k}_p99": s[k]["p99_wait_min"] for k in POLICIES},
                **{f"{k}_overtaken": s[k]["share_overtaken"] for k in POLICIES},
            })
    results["sweep"] = {"runs_per_point": args.sweep_runs, "points": sweep}
    results["elapsed_s"] = round(time.time() - t0, 1)
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["policies"], indent=1))
    print(f"elapsed {results['elapsed_s']} s")


if __name__ == "__main__":
    main()
