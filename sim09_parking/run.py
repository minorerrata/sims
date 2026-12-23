"""One row of parking spaces: every case, 10,000 car parks each (5,000 for the 160-car cases), seed 10,000.

    uv run python -I sim09_parking/run.py [--processes 4] [--out DIR]

Writes ``results.json`` (single source of every number) and ``picture_run.json`` (the full history of the car park
drawn in the video) into --out (default: this folder). numpy only. Each case draws from its own fixed seed, so the
number of processes does not change any result.
"""
import argparse
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim09_parking import model as M  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
WIDTH, WALK, DRIVE_KMH, ENTR = 2.5, 1.2, 10.0, 120                 # m, m/s, km/h, entrance in spaces from the door
HEAD = dict(rho=80)
CELLS = {
    "head": HEAD,
    "share10": dict(rho=80, door_share=0.10), "share25": dict(rho=80, door_share=0.25),
    "share50": dict(rho=80, door_share=0.50), "share75": dict(rho=80, door_share=0.75),
    "share100": dict(rho=80, door_share=1.0),
    "rho20": dict(rho=20), "rho40": dict(rho=40), "rho160": dict(rho=160, runs=5000),
    "rho20_all": dict(rho=20, door_share=1.0), "rho40_all": dict(rho=40, door_share=1.0),
    "rho160_all": dict(rho=160, door_share=1.0, runs=5000),
    "stays3": dict(rho=80, stays=3.0), "stays6": dict(rho=80, stays=6.0), "stays20": dict(rho=80, stays=20.0),
    "lognormal": dict(rho=80, stay="lognormal"), "fixed": dict(rho=80, stay="fixed"),
    "paper_gap": dict(rho=100, stays=20.0), "paper_door": dict(rho=100, stays=20.0, door_share=1.0),
}


def flip_speed(g, gt, d):
    """Drive/walk speed ratio c above which the door rule's mean time is lower.
    gap: k/c*(+1 if turned else -1) + k ; door: d/c + d  (space widths, common entrance term dropped)."""
    a = np.mean(np.where(gt, g, -g)) - np.mean(d)                  # coefficient of 1/c in gap minus door
    b = np.mean(g) - np.mean(d)
    return float(-a / b) if b > 0 else None


def cell(item):
    name, kw = item
    occ = M.simulate(**kw)
    n = len(occ)
    a = M.first_seen(occ)
    g, gt = M.first_gap(occ)
    d = M.door_first(occ)
    yes = np.ones(n, bool)
    n_closer = (~occ & (np.arange(1, occ.shape[1] + 1) < g[:, None])).sum(1)
    out = dict(params=kw, mean_closer_empty=float(n_closer.mean()), median_closer_empty=float(np.median(n_closer)), runs=n, parked=float(occ.sum(1).mean()), space1_empty=float((~occ[:, 0]).mean()),
               space1_empty_se=float((~occ[:, 0]).std() / n**.5), closer_than_gap_empty=float((d < g).mean()),
               closer_by_at_least={str(m): float((g - d >= m).mean()) for m in (5, 10, 20, 50)}, median_spaces_closer=float(np.median(g - d)),
               no_gap=float(gt.mean()), last_car=float(M.last_car(occ).mean()),
               mean_space=dict(first_seen=float(a.mean()), first_gap=float(g.mean()), door_first=float(d.mean())),
               median_space=dict(first_gap=float(np.median(g)), door_first=float(np.median(d))),
               density_1_2_3=[float(x) for x in occ[:, :3].mean(0)],
               flip_drive_over_walk=flip_speed(g, gt, d), speeds={})
    for kmh in (5, 7.5, 10, 15, 20):
        for walk in (1.0, 1.2, 1.4):
            for back in (False, True):
                f = lambda k, turned: M.trip_seconds(k, turned, WIDTH, kmh / 3.6, walk, ENTR, back)  # noqa: E731
                tg, td, ta = f(g, gt), f(d, yes), f(a, ~yes)
                diff = tg - td
                out["speeds"][f"{kmh:g}kmh_{walk}ms{'_return' if back else ''}"] = dict(
                    first_seen=float(ta.mean()), first_gap=float(tg.mean()), door_first=float(td.mean()),
                    door_saves=float(diff.mean()), se=float(diff.std() / n**.5), door_quicker_share=float((diff > 0).mean()))
    return name, out


def picture():
    """One real history for the animation: the lowest-index run in which space 1 is empty, the first gap is the
    median first-gap space or within one of it, exactly 80 cars are parked when you arrive, and the number of cars
    that parked elsewhere since space 1 was vacated is near its median (75 to 95)."""
    occ, t, hist = M.simulate(**HEAD, log=True)
    g, gt = M.first_gap(occ)
    T, K, D = (np.array([h[j] for h in hist]) for j in range(3))
    last = np.where(K == 1, D, -1.0).max(0)                       # when space 1 was last vacated
    since = (T > last).sum(0)
    ok = (~occ[:, 0] & (last > 0) & (np.abs(g - np.median(g)) <= 1) & (occ.sum(1) == 80) & ~gt & (since >= 75) & (since <= 95))
    i = int(np.argmax(ok))
    assert ok[i]
    closer = [int(x) + 1 for x in np.flatnonzero(~occ[i, :g[i] - 1])]
    info = dict(run_number=i + 1, first_gap=int(g[i]), first_seen=int(M.first_seen(occ)[i]), door_first=1,
                closer_empty_spaces=closer, cars_parked_elsewhere_since_space1_vacated=int(since[i]))
    hist_out = dict(info, you_arrive=float(t[i]), space1_vacated_at=float(last[i]),
                    occupied=[int(x) + 1 for x in np.flatnonzero(occ[i])],
                    events_arrive_space_leave=[[round(float(T[j, i]), 4), int(K[j, i]), round(float(D[j, i]), 4)] for j in range(len(T))])
    e = ~occ[:, 0] & (last > 0)
    return dict(info, median_cars_past_empty_space1=float(np.median(since[e])),
                median_empty_time_stays=float(np.median((t - last)[e]))), hist_out


def worlds(cells):
    """Everyone takes the first gap, against everyone drives to the door: mean seconds per driver."""
    out = {}
    for rho, a, b in ((20, "rho20", "rho20_all"), (40, "rho40", "rho40_all"), (80, "head", "share100"), (160, "rho160", "rho160_all")):
        for sp in cells[a]["speeds"]:
            x, y = cells[a]["speeds"][sp]["first_gap"], cells[b]["speeds"][sp]["door_first"]
            out[f"{rho}_{sp}"] = dict(all_first_gap=x, all_door_first=y, all_door_slower_by=y - x)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--out", type=pathlib.Path, default=HERE)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    order = sorted(CELLS.items(), key=lambda c: -c[1]["rho"] ** 2 * c[1].get("stays", 10))
    with Pool(a.processes) as p:
        pic = p.apply_async(picture)
        cells = dict(p.imap_unordered(cell, order))
        pic, hist = pic.get()
    r = dict(seed=M.SEED, base=dict(width_m=WIDTH, walk_ms=WALK, drive_kmh=DRIVE_KMH, entrance_spaces=ENTR),
             picture=pic, worlds=worlds(cells), cells={k: cells[k] for k in CELLS})
    (a.out / "results.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    (a.out / "picture_run.json").write_text(json.dumps(hist), encoding="utf-8", newline="\n")
    print(f"{time.time() - t0:.0f} s", pic)
    for k, c in r["cells"].items():
        b, b2, s2 = (c["speeds"][x] for x in ("10kmh_1.2ms", "10kmh_1.2ms_return", "20kmh_1.2ms"))
        fl = c["flip_drive_over_walk"]
        print(f"{k:10s} N{c['parked']:6.1f} s1empty {c['space1_empty']:.3f} closer {c['closer_than_gap_empty']:.3f} nogap {c['no_gap']:.3f} "
              f"seen/gap/door {c['mean_space']['first_seen']:.1f} {c['mean_space']['first_gap']:.1f} {c['mean_space']['door_first']:.1f} flip {fl and round(fl, 2)} "
              f"| saves {b['door_saves']:.0f}s ({b['door_quicker_share']:.2f}) return {b2['door_saves']:.0f} at20 {s2['door_saves']:.0f} | T {b['first_seen']:.0f} {b['first_gap']:.0f} {b['door_first']:.0f}")
