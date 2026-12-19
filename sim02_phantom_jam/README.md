# Phantom jam: who caused this traffic jam?

**Video:** "Who Caused This Traffic Jam? We Ran It 10,000 Times." (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. The opening illustration is AI-generated. Neither is part of this repository.

**Watch:** https://www.youtube.com/shorts/D2dlSsp4H7c

The channel: https://www.youtube.com/@tenthousandtuesdays

## The question

On a one-lane ring road with no crash and no roadworks, one driver brakes for two seconds. Does that driver cause the jam that follows?

## The model

The Nagel-Schreckenberg traffic model (Nagel and Schreckenberg, "A cellular automaton model for freeway traffic", J. Phys. I France 2 (1992) 2221–2229) on a ring. Each second, every car in turn:

1. speeds up by one step if it can, up to the top speed;
2. slows to fit the gap to the car ahead;
3. if it is moving, hesitates with a set chance and drops one speed step;
4. moves.

Cars never overtake. Each run is replayed with the brake and without it, using the same random draws (common random numbers), so the two differ only by the brake. The `sparse` case keeps the brake and removes cars.

Parameters (from `Params` in `model.py`, as saved in `results.json` under `params`):

| Parameter | Value | Note |
|---|---|---|
| Cell length | 7.5 m | Conventional scale for this model (scale as in Chowdhury, Santen and Schadschneider, Physics Reports 329, 2000). |
| Step | 1 second | |
| Top speed | 5 cells per step (135 km/h) | |
| Chance of hesitating | 0.3 each second, for a moving car | Assumption. |
| Ring | 150 cells (1,125 m) | Assumption. |
| Cars | 30 (26.7 per km) | Stated in the video. |
| Length of each run | 600 seconds (10 minutes) | Stated in the video ("minute 10"). |
| The brake | one car stops for 2 seconds, starting 60 seconds in | Stated in the video ("2 seconds"; "the brake: 60 s"). |
| Start-up | first 30 seconds not counted for jam detection | |
| A jam | 4 or more cars stopped in a row | Stated in the video. |
| Fewer cars | 18 cars (40% fewer) | Stated in the video. |
| Steady driver | never hesitates, keeps one extra space | Tested; not shown in the video. |
| Seed | 10000 | Stated in the video. |
| Runs | 10,000 per case | Stated in the video. |

The picture run is run 4 of the 10,000: the first run (by index) with a jam at minute 10 both with and without the brake, a jam before the brake, no jam with 18 cars, and the brake changes at least one car's position at some second. The rule is in `tokens.py`, not chosen by eye.

## Assumptions and limits

The model leaves out more lanes, overtaking, merging, lorries, hills and bends, drivers who look further ahead than one car, and real braking distances. The road is a ring, so a jam can meet its own tail. The hesitation chance and the ring size are assumed. "A jam at minute 10" depends on the definition: with 3 stopped cars it is 84.8% in both cases, with 6 it is 23.7% (brake) and 23.9% (no brake). This is a model, not a study of a real road, and not driving advice.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python sim02_phantom_jam/run.py
uv run python -I sim02_phantom_jam/tokens.py
```

`run.py` runs the density sweep (1,000 runs per setting) and the 10,000-run cases, and rewrites `results.json` and `sweep.json`. It took about 2.7 minutes on a busy shared computer ([REPRODUCE.md](../REPRODUCE.md)). `tokens.py` then adds the derived numbers, run 1 and the picture run (`pic`, `timespace_pic.npz`). With `--script PATH` it instead checks every number quoted in a narration script against `results.json`. Timing fields vary by machine; everything else is deterministic.

## Every number in the video

Times are approximate positions in the 57-second video. Percentages are stored as fractions (0.6187 is shown as 62%).

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:05 | "a simulation, 30 cars, seed 10000" | 30; 10000 | `params.cars`; `seed` | |
| 0:07 | "One lane, 30 cars" | 30 | `params.cars` | |
| 0:08 | "run 4 of 10,000" | 4 | `pic.run_number` | First run meeting the picture rules (zero-based index 3 in `pic.run_index`). |
| 0:11 | "This driver brakes for 2 seconds" | 2 | `params.tap_s` | |
| 0:13 | "BRAKE: 2 s" | 2 | `params.tap_s` | |
| 0:18 | "10,000 runs" | 10000 | `runs` | |
| 0:20 | "a jam at minute 10", "4+ cars stopped in a row" | 4 | `params.jam_min_cars` | |
| 0:22 | "62% of runs were jammed" (with the brake) | 0.6187 | `tap.share_jam_at_10` | Share of 10,000 runs with a jam at minute 10. |
| 0:29 | "We deleted the brake ... 62%" | 0.6188 | `notap.share_jam_at_10` | Same runs, brake removed. |
| 0:33 | "the brake: 60 s" | 60 | `params.tap_start_s` | |
| 0:33 | "In 97% of runs, a jam was already there before the brake" | 0.9713 | `tap.share_jam_before_tap` | |
| 0:43 | "Take away 40% of the cars" | 0.4 | `params.sparse_removed` | |
| 0:43 | "18 cars" | 18 | `params.sparse_cars` | 30 cars less 40%. |
| 0:46 | "Jams: under 1%" (on screen 0.8%) | 0.0077 | `sparse.share_jam_at_10` | With the brake and 18 cars. |
| 0:49 | Closing card: with the brake 62%; brake deleted, same; 40% fewer cars 0.8% | 0.6187; 0.6188; 0.0077 | `tap.share_jam_at_10`; `notap.share_jam_at_10`; `sparse.share_jam_at_10` | |

Numbers in the video description (the final cut does not show them):

| Said | Value | Key in `results.json` | How derived |
|---|---|---|---|
| Median first jam 34 seconds in | 34 | `derived.median_onset_s` | `tap.median_onset_min` (0.567) times 60, rounded. Jams are only detected from 30 s, so this is 4 s after detection starts. |
| Jam moves backwards in 99.3% of jammed runs | 0.9927 | `tap.share_behind` | |
| Mean speed 15.1 km/h over 6,187 runs | 15.09; 6187 | `tap.front_speed_mean_kmh`; `tap.front_speed_runs` | |
| Nine in ten between 10.0 and 18.9 km/h | 9.96; 18.85 | `tap.front_speed_p05_kmh`; `tap.front_speed_p95_kmh` | 5th and 95th percentiles. |
| About 20 km/h in a 2008 field experiment; 4.9 km/h slower | 20.0; 4.9 | `derived.s1_front_kmh`; `check.front_speed_abs_diff_s1_kmh` | The 20 is the value reported by the 2008 paper (Sugiyama et al.), not a simulation result. |
| Steady driver 60.8% against 61.9% | 0.6076; 0.6187 | `steady1.share_jam_at_10`; `tap.share_jam_at_10` | |
| Difference -1.1 points, standard error 0.7 | -0.0111; 0.0069 | `steady1_vs_tap.share_jam_diff`; `steady1_vs_tap.se_diff` | |
| 3 stopped cars: 84.8% with brake and without | 0.8476; 0.8476 | `tap.share_jam_at_10_n3`; `notap.share_jam_at_10_n3` | |
| 6 stopped cars: 23.7% with brake, 23.9% without | 0.2374; 0.239 | `tap.share_jam_at_10_n6`; `notap.share_jam_at_10_n6` | |
| Scale: 7.5 m per cell, 1 second per step, top speed 135 km/h, 30% chance of easing off | 7.5; 1.0; 135.0; 0.3 | `params.cell_m`; `params.step_s`; `params.vmax_kmh`; `params.p_hesitate` | |

Not traced to a key: the on-screen playback speeds (x3, x11) and the "CLEARED" and "YOU" labels are animation, not statistics. The 2008 and 2018 experiments are cited from their papers in the video description, not computed here.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `sweep.json`, `timespace_pic.npz`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
