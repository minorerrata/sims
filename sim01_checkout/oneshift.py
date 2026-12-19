"""Pick and export one illustrative shift (same customers under every policy) for animation.

The pick rule is mechanical and stated on screen if asked: the first run in the episode's
seed stream where "you" (first arrival after minute 60) wait between 4 and 9 minutes
under "shortest line" and are overtaken. Nothing is cherry-picked beyond that rule.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim01_checkout.model import POLICIES, Params, draw_customers, simulate  # noqa: E402
from sim01_checkout.run import SEED, TAG_TIME  # noqa: E402


def pick(max_runs: int = 2000):
    p = Params()
    root = np.random.default_rng(SEED)
    for idx in range(max_runs):
        cust_seed, *pol_seeds = root.integers(0, 2**63, size=1 + len(POLICIES))
        a, s = draw_customers(p, np.random.default_rng(cust_seed))
        tag = int(np.searchsorted(a, TAG_TIME))
        runs = {
            k: simulate(k, a, s, p.tills, np.random.default_rng(ps), log_events=True)
            for k, ps in zip(POLICIES, pol_seeds)
        }
        sh = runs["shortest"]
        if 4 <= sh.wait[tag] <= 9 and sh.overtaken()[tag]:
            return {"run_index": idx, "tag": tag, "params": p, "arrival": a, "service": s, "runs": runs}
    raise RuntimeError("no run matched the pick rule")


if __name__ == "__main__":
    r = pick()
    print("run", r["run_index"], "tag", r["tag"])
    for k, run in r["runs"].items():
        print(k, "your wait %.2f min" % run.wait[r["tag"]], "overtaken", bool(run.overtaken()[r["tag"]]))
