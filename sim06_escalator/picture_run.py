"""Picture run of the escalator Short: regenerates the single run drawn in the animation, with this folder's model.py and seed.

    uv run python -I sim06_escalator/picture_run.py [--out DIR] [--npz]

Writes picture_run.json (default: this folder; --npz also writes the per-person times as picture_run.npz).

Rule (fixed before the run was looked at; clause (3) is there so that the video's "4 in 10 walk" is true of the picture, since run 1 had 171 walkers): the lowest run index of headline.crowd_N500 (seed 10000) in which (1) B clears sooner than A and
(2) under A the last walker is off before the last stander, (3) 195 to 205 of the 500 want to walk. Runs are drawn in chunks of 1000 (model.CHUNK), so index i of chunk 0 is the
draw column i of a (500, 1000) array: the export reproduces that exact draw, never a smaller one. Writes picture_run.npz and picture_run.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim06_escalator import model as M  # noqa: E402

SEED, N = 10_000, 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--npz", action="store_true")
    ap.add_argument("--walkers", type=int, nargs=2, default=[195, 205], help="phase 2 rule (c): walker count of the picture run within this inclusive range (the chip says 4 in 10: 200 of 500)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    D = M.draws(SEED, "crowd", N, N, M.CHUNK, 0)
    SA, SB = M.simulate("A", D, {}), M.simulate("B", D, {})
    mA, mB = M.metrics(SA), M.metrics(SB)
    wt = SA["wtype"]
    xA, xB = SA["exit"], SB["exit"]
    lastW = np.where(wt, xA, -np.inf).max(0)
    lastS = np.where(~wt, xA, -np.inf).max(0)
    nwalk = wt.sum(0)
    ok = (mB["clear_s"] < mA["clear_s"]) & (lastW < lastS) & (nwalk >= a.walkers[0]) & (nwalk <= a.walkers[1])
    idx = int(np.nonzero(ok)[0][0])
    print("share of chunk-0 runs meeting both conditions:", float(ok.mean()), "first index:", idx)
    i = idx
    arr = np.zeros(N)
    nw = int(wt[:, i].sum())
    wk_idx = np.nonzero(wt[:, i])[0]
    yellow = int(wk_idx[(nw - 1) // 2])               # median walker in arrival (index) order; the lower of two when even
    res = dict(
        run_index=idx, run_number=idx + 1, rule=f"lowest run index in chunk 0 where B clears sooner, the last walker is off before the last stander under A, and {a.walkers[0]} to {a.walkers[1]} of 500 want to walk", chunk=0, seed=SEED, n=N, n_walkers=nw,
        yellow=yellow, yellow_rank_among_walkers=(nw - 1) // 2 + 1,
        clear_A_s=float(mA["clear_s"][i]), clear_B_s=float(mB["clear_s"][i]),
        last_walker_off_A_s=float(lastW[i]), last_stander_off_A_s=float(lastS[i]),
        yellow_t_A_s=float(xA[yellow, i]), yellow_t_B_s=float(xB[yellow, i]),
        t_walker_A_s=float(mA["t_walker"][i]), t_walker_B_s=float(mB["t_walker"][i]),
        t_stander_A_s=float(mA["t_stander"][i]), t_stander_B_s=float(mB["t_stander"][i]),
        t_all_A_s=float(mA["t_all"][i]), t_all_B_s=float(mB["t_all"][i]),
    )
    z = {}
    for pol, S in (("A", SA), ("B", SB)):
        for k in ("entry", "exit"):
            z[f"crowd_{pol}_{k}"] = S[k][:, i].astype(np.float32)
        z[f"crowd_{pol}_lane"] = S["lane"][:, i].astype(np.int8)
        z[f"crowd_{pol}_walking"] = S["walking"][:, i]
    z["crowd_wtype"] = wt[:, i]
    # quiet escalator: the same run index of the 30 a minute stream, policy A
    nq = M.stream_n(30)
    DQ = M.draws(SEED, "stream", 30, nq, M.CHUNK, 0)
    SQ = M.simulate("A", DQ, {})
    act = SQ["act"][:, i]
    z["quiet_arr"] = SQ["arr"][:, i].astype(np.float32)
    z["quiet_entry"] = SQ["entry"][:, i].astype(np.float32)
    z["quiet_exit"] = SQ["exit"][:, i].astype(np.float32)
    z["quiet_lane"] = SQ["lane"][:, i].astype(np.int8)
    z["quiet_walking"] = SQ["walking"][:, i]
    z["quiet_wtype"] = SQ["wtype"][:, i]
    z["quiet_act"] = act
    qt = SQ["exit"][:, i] - SQ["arr"][:, i]
    res["quiet_n"] = int(act.sum())
    res["quiet_wait_max_s"] = float(np.nanmax((SQ["entry"][:, i] - SQ["arr"][:, i])[act]))
    res["quiet_t_walker_s"] = float(np.nanmean(qt[act & SQ["wtype"][:, i]]))
    res["quiet_t_stander_s"] = float(np.nanmean(qt[act & ~SQ["wtype"][:, i]]))
    if a.npz:
        np.savez_compressed(out / "picture_run.npz", **z)
    (out / "picture_run.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
