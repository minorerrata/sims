# Reproduction record

Run on 19 December 2026 (UTC) with Python 3.12 and the pinned dependencies (NumPy 2.3.5, pytest 8.4.2), on a shared Windows desktop, one job at a time at below-normal priority on a shared CPU, from a scratch copy of this repository so the committed outputs were not overwritten.

## Tests

`uv run pytest`: **150 passed**, 0 failed, 55 seconds.

## Re-running each simulation at the default 10,000 runs

For each simulation: `run.py` with default arguments, then `tokens.py`. The regenerated output files were then compared with the committed ones. Wall-clock times are for a shared, busy CPU, so they are longer than a quiet laptop would need.

| Simulation | Wall time (run.py) | results.json | Other outputs |
|---|---|---|---|
| `sim01_checkout` | 157 s | identical | none |
| `sim02_phantom_jam` | 164 s | identical except one timing field (`sweep.elapsed_s`) | `sweep.json` and `timespace_pic.npz` identical |
| `sim03_plane_boarding` | 657 s (main 102, long 245, sens 61, audit 249) | identical | `sens.json` and the four `.npz` files identical |
| `sim04_bus_bunching` | 255 s (main 114, sens 141) | identical | `sens.json` identical; `runs_main.npz` identical (the two `t_first_bunch_s` arrays hold NaN, which compare unequal under a plain equality test but match position for position) |
| `sim05_optimal_stopping` | 3 s | identical | `sens.json` and `runs_main.npz` identical |

"Identical" means every value equal (floats to a relative 1e-9), ignoring the machine-dependent timing fields. `tokens.py` finished with "all tokens resolve and match" where it carries a check.

## Numbers in the videos against the regenerated results

Each figure printed in a video's description (and shown on screen) was compared with the regenerated `results.json`.

### Checkout queues (`sim01_checkout/results.json`)

| Number in the video | Regenerated | Key |
|---|---|---|
| 42% watch a later arrival served first (separate lines, no switching) | 41.59% | `policies.shortest.share_overtaken` |
| 36% with switching | 36.09% | `policies.jockey.share_overtaken` |
| 0% in one big queue | 0.0% | `policies.shared.share_overtaken` |
| Mean wait one queue 2.84 min; separate with switching 2.82 min | 2.838; 2.824 | `policies.shared.mean_wait_min`; `policies.jockey.mean_wait_min` |
| Separate lines, no switching 3.44 min | 3.442 | `policies.shortest.mean_wait_min` |
| Run 1: 11 s of shopping, 14.0 min wait, 8.6 min basket ahead, 14 overtake you | 11; 13.96; 8.63; 14 | `run1` |

### Phantom jam (`sim02_phantom_jam/results.json`)

| Number in the video | Regenerated | Key |
|---|---|---|
| Jam at minute 10 with the brake 61.9%; without 61.9% | 61.87%; 61.88% | `tap.share_jam_at_10`; `notap.share_jam_at_10` |
| Jam already formed before the brake in 97% of runs | 97.13% | `tap.share_jam_before_tap` |
| Median first jam 34 s in | 0.567 min (34 s) | `tap.median_onset_min` |
| 18 cars: 0.8% | 0.77% | `sparse.share_jam_at_10` |
| Jam travels backwards in 99.3% of jammed runs, 15.1 km/h mean, 6,187 runs, 10.0 to 18.9 | 99.27%; 15.09; 6187; 9.96 to 18.85 | `tap.share_behind`, `front_speed_mean_kmh`, `front_speed_runs`, `front_speed_p05_kmh`, `front_speed_p95_kmh` |
| Steady driver 60.8% | 60.76% | `steady1.share_jam_at_10` |
| Jam sizes 3 and 6 stopped cars: 84.8% / 23.7% (brake), 84.8% / 23.9% (no brake) | 84.76% / 23.74%; 84.76% / 23.90% | `tap.share_jam_at_10_n3`, `_n6`; `notap...` |
| Picture is run 4 | `pic` run index 3 (zero-based) | `pic` |

### Plane boarding (`sim03_plane_boarding/results.json`; Short and long)

| Number in the video | Regenerated | Key |
|---|---|---|
| Three zones 5:29; random 4:44 | 328.8 s; 284.09 s | `base.blocks.mean_board_s`; `base.random.mean_board_s` |
| Random faster in 96% of flights, plan 4%, tie 0.45% | 95.68%; 3.87%; 0.45% | `paired.random_vs_blocks` |
| 45 seconds saved | 44.71 s | `paired.random_vs_blocks.mean_b_minus_a_s` |
| No bags: gap 3% (from 16%), random wins 64% | 3.44%; 15.74%; 63.91% | `derived.nobags_gap_pct`, `derived.base_gap_pct`, `paired.nobags_random_vs_blocks` |
| Fastest order 2:38, 0.48 of the plan | 157.69 s; 0.48 | `base.steffen.mean_board_s`; `derived.steffen_over_blocks` |
| Back row first 7:22 (Short and long) | 442.23 s | `base.back_to_front.mean_board_s` |
| Windows, middles, aisles 3:24 | 204.02 s | `base.wilma.mean_board_s` |
| 7 passengers moved: 12% longer, still 38% faster than random | 11.77%; 37.96% | `swap10_penalty` |

### Bus bunching (`sim04_bus_bunching/results.json`)

| Number in the video | Regenerated | Key |
|---|---|---|
| Average wait, leave it: 6:51 | 410.6 s | `cases.none.mean_wait_s.mean` |
| One more bus: 6:23 | 383.0 s | `cases.extra_bus.mean_wait_s.mean` |
| Hold to the headway: 3:27; timetable hold 3:31 | 206.9 s; 211.1 s | `cases.headway_hold...`; `cases.schedule_hold...` |

### The 37% rule (`sim05_optimal_stopping/results.json`)

| Number in the video | Regenerated | Key |
|---|---|---|
| 37% rule finds the best flat in 38% of hunts | 38.21% | `cases.r37.p_best.mean` |
| Stuck with the last flat in 35% of hunts (3,524) | 35.24% | `cases.r37.stuck_share` |
| Picture is hunt 19 | `pic` run index 18 (zero-based) | `pic` |

### Escalator (`sim06_escalator/results.json`)

Run on 26 December 2026 with `run.py` at the defaults (119 s, same shared desktop). `results.json` came out identical apart from the timing field (`timing_s`). `uv run pytest` for the whole repository: 176 passed, 8 skipped (they need the narration script, which is not in this repository). `tokens.py`: every number matches.

| Number in the video | Regenerated | Key |
|---|---|---|
| Last person off: walk left 399 s, everybody stands 343 s | 398.88 s; 343.33 s | `headline.crowd_N500.A.clear_s.mean`; `.B.clear_s.mean` |
| 14% sooner, in 10,000 of 10,000 runs | 13.93%; 100% | `headline.crowd_N500.clear_ratio_B_over_A`; `.share_B_faster_clear` |
| Walkers 141 s to 205 s; standers 233 s to 205 s | 141.42 to 205.05; 232.77 to 204.97 | `headline.crowd_N500`: `t_walker`, `t_stander` |
| Average person 196.5 s to 205.0 s | 196.49; 205.0 | `headline.crowd_N500`: `t_all` |
| Quiet escalator: walkers save 28 s | 28.08 s | `headline.low_demand_30pm.diff_A_minus_B.t_walker.mean` |

### Parking (`sim09_parking/results.json`)

Run on 24 December 2026 with `run.py --processes 1` at the defaults (151 s, same shared desktop at below-normal priority). `results.json` and `picture_run.json` came out identical, byte for byte. `uv run pytest sim09_parking`: 7 passed. `tokens.py`: every number matches.

| Number in the video | Regenerated | Key |
|---|---|---|
| A closer space was empty 94% of the time | 94.33% | `cells.head.closer_than_gap_empty` |
| 50 or more spaces closer: half the time | 51.02% | `cells.head.closer_by_at_least.50` |
| Average trip: door first 122 s, first gap 175 s | 122.4 s; 175.0 s | `cells.head.speeds.10kmh_1.2ms` |
| Everyone door first: 236 s | 235.7 s | `worlds.80_10kmh_1.2ms` |
| Stops paying when three in four others do it | saves 0.03 s | `cells.share75.speeds.10kmh_1.2ms.door_saves` |
| Stops paying if turning costs more than 53 s | 52.6 s | `cells.head.speeds.10kmh_1.2ms.door_saves` |
| Car park 7,674: 81 cars arrived while the space by the door stood empty; race 1:51 and 2:52 | 81; 111.0 s; 171.9 s | `picture`; `picture_run.json` |

The remaining numbers in each description are tokens in the same files and were verified by the `tokens.py` checks, which compare every quoted value with `results.json` at the precision shown.

## Licence

This file is licensed CC BY 4.0. A Minor Errata production.
