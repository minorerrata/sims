""""Every jerk you dated twice was good-looking": the smallest town that shows it.

Run:  uv run python sim10_second_dates/model.py      (about 2 s; writes results.json)

THE TOWN (all ASSUMED; no survey data is used or claimed)
  10,000 single people. Each gets a looks score and a kindness score, dealt
  independently (standard normal). "Good-looking" = looks above the town median.
  "Jerk" = kindness in the town's bottom fifth. So one person in five is a jerk,
  whatever their looks.
YOU
  go on a first date with all 10,000. You see someone again if
      looks + kindness + your mood that night  >  your bar
  mood ~ Normal(0, 0.5); the bar is set so that you see half of them again.
  The only thing that matters is the trade-off: either quality can make up for
  the other. The variants below show which assumptions keep the effect and
  which make it vanish.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 10000
N = 10000
JERK_SHARE = 0.20


def town(rng, n=N, link=0.0, dist="normal"):
    if dist == "uniform":
        looks = rng.uniform(-1.732, 1.732, n)
        kind = rng.uniform(-1.732, 1.732, n)
    else:
        looks = rng.standard_normal(n)
        kind = link * looks + np.sqrt(1 - link ** 2) * rng.standard_normal(n)
    return looks, kind


def measure(looks, kind, kept):
    good = looks > np.median(looks)
    jerk = kind < np.quantile(kind, JERK_SHARE)
    d = kept
    out = {
        "town_corr": float(np.corrcoef(looks, kind)[0, 1]),
        "town_jerk_rate_goodlooking": float(jerk[good].mean()),
        "town_jerk_rate_plain": float(jerk[~good].mean()),
        "seen_again": int(d.sum()),
        "dates_corr": float(np.corrcoef(looks[d], kind[d])[0, 1]) if d.sum() > 2 else None,
        "jerks_seen_again": int((jerk & d).sum()),
        "jerks_seen_again_goodlooking": int((jerk & d & good).sum()),
        "jerks_seen_again_plain": int((jerk & d & ~good).sum()),
        "plain_jerks_in_town": int((jerk & ~good).sum()),
        "goodlooking_jerks_in_town": int((jerk & good).sum()),
        "jerk_rate_among_goodlooking_dates": float(jerk[d & good].mean()) if (d & good).any() else None,
        "jerk_rate_among_plain_dates": float(jerk[d & ~good].mean()) if (d & ~good).any() else None,
    }
    j = out["jerks_seen_again"]
    out["share_of_your_jerks_goodlooking"] = out["jerks_seen_again_goodlooking"] / j if j else None
    return out


def run(seed=SEED, rule="tradeoff", w_looks=1.0, w_kind=1.0, mood=0.5, keep=0.5,
        link=0.0, dist="normal", kind_blur=0.0, league=None):
    """One town, one year of dates. Returns the measurements."""
    rng = np.random.default_rng(seed)
    looks, kind = town(rng, link=link, dist=dist)
    noise = mood * rng.standard_normal(N)
    seen_kind = kind + kind_blur * rng.standard_normal(N)  # how well you can judge kindness
    if rule == "tradeoff":
        score = w_looks * looks + w_kind * seen_kind + noise
        kept = score > np.quantile(score, 1 - keep)
    elif rule == "looks_only":
        score = looks + noise
        kept = score > np.quantile(score, 1 - keep)
    elif rule == "kindness_only":
        score = seen_kind + noise
        kept = score > np.quantile(score, 1 - keep)
    elif rule == "both_required":      # must clear a bar on looks AND a bar on kindness
        t = np.sqrt(keep)              # each bar passes sqrt(keep), so about `keep` pass both
        kept = (looks + noise > np.quantile(looks + noise, 1 - t)) & \
               (seen_kind > np.quantile(seen_kind, 1 - t))
    elif rule == "either_enough":      # good-looking OR kind is enough
        t = 1 - np.sqrt(1 - keep)
        kept = (looks + noise > np.quantile(looks + noise, 1 - t)) | \
               (seen_kind > np.quantile(seen_kind, 1 - t))
    elif rule == "random":
        kept = rng.random(N) < keep
    else:
        raise ValueError(rule)
    if league is not None:
        # they must say yes too: the top `league` share (by looks + kindness) turn you down
        total = looks + kind
        kept = kept & (total < np.quantile(total, 1 - league))
    return measure(looks, kind, kept)


VARIANTS = [
    ("MAIN: trade-off, mood 0.5, see half again", {}),
    ("no mood noise (hard bar)", {"mood": 0.0}),
    ("mood noise 1.0", {"mood": 1.0}),
    ("mood noise 2.0 (you barely choose)", {"mood": 2.0}),
    ("picky: see one in five again", {"keep": 0.2}),
    ("easy: see four in five again", {"keep": 0.8}),
    ("looks count double", {"w_looks": 2.0}),
    ("kindness counts double", {"w_kind": 2.0}),
    ("you can hardly judge kindness on a date (blur 2.0)", {"kind_blur": 2.0}),
    ("uniform scores, not bell-shaped", {"dist": "uniform"}),
    ("the best fifth turn YOU down", {"league": 0.2}),
    ("true link +0.3 (kind people ARE better-looking)", {"link": 0.3}),
    ("true link +0.5", {"link": 0.5}),
    ("true link -0.3 (the folk belief is true)", {"link": -0.3}),
    ("good-looking OR kind is enough", {"rule": "either_enough"}),
    ("VANISHES: must be good-looking AND kind", {"rule": "both_required"}),
    ("VANISHES: you choose on looks alone", {"rule": "looks_only"}),
    ("VANISHES: you choose on kindness alone", {"rule": "kindness_only"}),
    ("VANISHES: you see people again at random", {"rule": "random"}),
]


def many(kwargs, towns=200):
    """The same measurement over `towns` different towns (seeds SEED+1 ...)."""
    rows = [run(seed=SEED + 1 + i, **kwargs) for i in range(towns)]
    keys = ["dates_corr", "jerks_seen_again", "jerks_seen_again_plain",
            "share_of_your_jerks_goodlooking", "plain_jerks_in_town",
            "jerk_rate_among_goodlooking_dates", "jerk_rate_among_plain_dates", "seen_again"]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r[k] is not None], dtype=float)
        out[k] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())} if len(v) else None
    return out


def export(path=None, seed=SEED, mood=0.5, keep=0.5):
    """The main town, person by person, for the pictures: the same draws in the same order as run() with its defaults. Changes no number."""
    rng = np.random.default_rng(seed)
    looks, kind = town(rng)
    noise = mood * rng.standard_normal(N)
    score = looks + kind + noise
    kept = score > np.quantile(score, 1 - keep)
    good, jerk = looks > np.median(looks), kind < np.quantile(kind, JERK_SHARE)
    assert measure(looks, kind, kept) == run(seed=seed)
    if path:
        np.savez_compressed(path, looks=looks, kind=kind, mood=noise, kept=kept, jerk=jerk, good=good)
    return dict(looks=looks, kind=kind, mood=noise, kept=kept, jerk=jerk, good=good)


if __name__ == "__main__":
    results = {"seed": SEED, "n": N, "variants": {}}
    main = run()
    results["main"] = main
    print(f"MAIN TOWN (seed {SEED}, {N} people)")
    for k, v in main.items():
        print(f"  {k:38s} {v if isinstance(v, int) else round(v, 3)}")
    results["main_200_towns"] = many({})
    print("\nSAME, OVER 200 OTHER TOWNS (mean, min, max)")
    for k, v in results["main_200_towns"].items():
        print(f"  {k:38s} {v['mean']:9.3f} {v['min']:9.3f} {v['max']:9.3f}")
    print("\nVARIANTS (seed %d)" % SEED)
    print(f"  {'assumption':52s} {'corr':>6s} {'jerks':>6s} {'plain':>6s} {'%good':>6s} {'jerk%GL':>8s} {'jerk%PL':>8s}")
    for name, kw in VARIANTS:
        r = run(**kw)
        results["variants"][name] = r
        f = lambda x, p=2: "   n/a" if x is None else f"{x:6.{p}f}"
        print(f"  {name:52s} {f(r['dates_corr'])} {r['jerks_seen_again']:6d} {r['jerks_seen_again_plain']:6d} "
              f"{f(None if r['share_of_your_jerks_goodlooking'] is None else 100*r['share_of_your_jerks_goodlooking'],0)} "
              f"{f(None if r['jerk_rate_among_goodlooking_dates'] is None else 100*r['jerk_rate_among_goodlooking_dates'],1):>8s} "
              f"{f(None if r['jerk_rate_among_plain_dates'] is None else 100*r['jerk_rate_among_plain_dates'],1):>8s}")
    with open(HERE / "results.json", "w", newline="\n") as fh:
        json.dump(results, fh, indent=1)
        fh.write("\n")
    print("\nwrote results.json")
