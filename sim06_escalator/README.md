# The escalator: stand on both sides, or walk on the left?

**Video:** "Should Walking Up the Escalator Be Banned? (10,000 Runs)" (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. The opening illustration is new artwork made for this video; every other picture is drawn in code from the simulation. The video itself is not part of this repository.

**Watch:** <https://www.youtube.com/shorts/3YyEDPOv5A4>

## The question

On one escalator, 500 people arrive at once and 40% of them want to walk. Does the last person get off sooner if everybody stands, on both sides, than if one side stands and the other walks? And who gains, and who pays?

## The model

One up escalator, 24 m of rise, as two lanes (`model.py`, `run.py`). Everyone queues at the foot and steps on one at a time, then rides to the top.

- **Policy A (stand right, walk left):** walkers use the left lane and walk up it; standers use the right lane.
- **Policy B (everybody stands):** both lanes are standing lanes; everyone stands.
- A person enters when the person ahead in their lane has moved far enough on (own space, own speed) and leaves the top no sooner than the person ahead can clear it. A faster walker stuck behind a slower person is held to the leader's pace. Closed form: `e = H + cummax(a - H)`, `x = D + cummax(e + T - D)` (see `model.py`).
- The same crowd (who wants to walk, who arrives when, walker speeds) is replayed under A and under B for every run (common random numbers, seed 10000), so the comparison is paired. Every difference in `results.json` is A minus B, so a positive time difference means standing on both sides (B) is faster.
- The headline case is a crowd of 500 arriving at once. The "quiet" case is a stream of 30 people a minute for 600 s. The "steady heavy stream" case is 150 (or 120) a minute for 600 s; there `served_ph` counts the people who finished the ride inside the window, which is biased towards the shorter walking ride, so the video and its description call it a direction, not a size.

Parameters (the full list, with sources or "assumption", is `params` in `results.json`):

| Parameter | Value | Where it comes from |
|---|---|---|
| Rise | 24 m (sweep 5, 10, 18, 24, 30); ride length 2 x rise (30 degrees) | A published trial report's escalator [E3]; geometry from [E5] |
| Escalator speed | 0.72 m/s (sensitivity 0.5 to 0.75) | [E5]; [E3] uses 0.75 |
| Step depth | 0.4 m | [E3], [E5], [E9] |
| Standing occupancy | 0.5 (space 0.8 m, headway 1.11 s) | [E5] (assumed there); [E9] cross-check |
| Walking occupancy | 0.3333 (three steps per walker, space 1.2 m) | [E5], [E3] |
| Walker speed | mean 0.6 m/s, sd 0.15, lognormal clipped 0.2 to 1.2 | **Assumption.** [E5] assumes 0.6, [E3] 0.5; there is no measured value |
| Share who want to walk | 40% (sweep 10% to 90%; 65% at 5 m down to 40% at 24 m when tied to rise) | [E3] assumed 40%; [E7] read off a chart (approximate) |
| Walker fatigue | 0 (sensitivity: 2.5% to 10% stop and stand) | **Assumption**, no source |
| Standers drifting into the walking lane ("leak") | 0 (sensitivity 10% and 30%) | **Assumption** |
| Compliance (walkers who stand when asked) | 100% (sensitivity 70% to 95%) | **Assumption** [E2] |
| Arrivals | crowds of 200, 500, 1,000 at t = 0; streams of 30 to 250 a minute for 600 s | **Assumption**; 600 s window is ours |
| Seed, runs | 10000; 10,000 for the headline and coupled cells, 1,000 per sweep cell | stated in the video |

## Assumptions and limits

This is a model of one escalator for curiosity, not advice for any station. It leaves out crowding at the top, luggage, people stepping across, and trains delivering the crowd in bursts. It assumes everybody complies, nobody tires, and nobody drifts into an empty walking lane (the sensitivities in `results.json` show what changes: if 10% to 30% of standers drift, the 56 s gap falls to 23 s; at 70% compliance it is 40 s). The walker speed is an assumed figure. No operator's trial result is used as ours.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python -I sim06_escalator/run.py
uv run python -I sim06_escalator/tokens.py
uv run python -I sim06_escalator/picture_run.py
```

`run.py` runs all cells and rewrites `results.json` (about 2 minutes and under 300 MB on the machine we used; `--quick --out DIR` is a 6 s smoke test that writes elsewhere). `tokens.py` is read-only: it computes every named number below from `results.json`, and with `--script PATH` checks every number quoted in a narration script against it. `picture_run.py` regenerates `picture_run.json`, the run drawn in the animation (run 5; add `--npz` for its per-person times). The tests check the model against hand-worked cases and the saturated closed form, that the paired draws do not depend on the parameters, and that the committed `results.json` agrees with the analytic expectation. Timing fields (`timing_s`) vary by machine; everything else is deterministic.

## The picture run

The animation shows one run of the 10,000. The rule was fixed before it was looked at: the lowest run index of the 500-person crowd (seed 10000, first chunk of 1,000 draws) in which (1) standing on both sides clears first, (2) under A the last walker is off before the last stander, and (3) 195 to 205 of the 500 want to walk (so that "4 in 10 walk" is true of the picture; run 1 had 171). That is **run 5** (index 4, 204 walkers, `picture_run.json`). Its own times differ from the averages: A clears at 394 s, B at 343 s, and the walking lane is empty from 245 s. The yellow walker (the median walker in arrival order) takes 145 s under A and 209 s under B. The clock beside "YOU" counts to 3:25 (205 s), the 10,000-run **average** for a walker under B, not this walker's own 209 s.

## Every number in the video

Times are approximate positions in the 56-second video. Keys are paths into `results.json`; `H` is `headline.crowd_N500`. Percentages are stored as fractions (0.1393 is shown as 14%).

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:07 | "500 people, all at once"; `a simulation · 500 people` | 500 | `H.size` | |
| 0:09 | "4 in 10 want to walk"; `4 in 10 walk` | 0.4 | `H.P.w` | 0.4 x 10 |
| 0:13 | `seed 10000 · run 5 of 10,000` | 10000; 5; 10000 | `seed`; `picture_run.json` `run_number`; `runs` | Picture run: see above. |
| 0:24 | `LAST PERSON OFF` walk-left 399 s | 398.88 | `H.A.clear_s.mean` | Mean over 10,000 runs of the time until the last person is off. |
| 0:24 | `LAST PERSON OFF` everybody stands 343 s | 343.33 | `H.B.clear_s.mean` | |
| 0:24 | "about 14% sooner"; `14% SOONER` | 0.1393 | `H.clear_ratio_B_over_A` | 1 minus 0.861 (343.3 / 398.9). |
| 0:26 | "10,000 runs"; counter to 10,000 | 10000 | `runs` | |
| 0:28 | "Standing finished first every time"; `10,000 of 10,000` | 1.0 | `H.share_B_faster_clear` | Share of runs in which B cleared first, x 10,000. For 200 people it is 99.8%, so "every time" is tied to the 500. |
| 0:33 | Walkers `141 s -> 205 s`, `+64 s`; "about a minute later" | 141.42; 205.05; 63.62 | `H.A.t_walker.mean`; `H.B.t_walker.mean`; `H.diff_A_minus_B.t_walker.mean` | Queue plus ride, mean over runs; the `+64 s` is A minus B with its sign flipped. |
| 0:36 | Standers `233 s -> 205 s`, `-28 s`; "about half a minute sooner" | 232.77; 204.97; 27.80 | `H.A.t_stander.mean`; `H.B.t_stander.mean`; `H.diff_A_minus_B.t_stander.mean` | |
| 0:38 | `AVERAGE PERSON 196.5 s -> 205.0 s`, `+8.5 s`; "The average person: not faster" | 8.515 | `H.diff_A_minus_B.t_all.mean` | Mean time for everyone: 196.5 s under A, 205.0 s under B. Sign flipped. |
| 0:32 | The YOU clock counts to 3:25 | 205.05 | `H.B.t_walker.mean` | 205 s = 3:25. |
| 0:49 | `YOU 2:21 -> 3:25` | 141.42; 205.05 | `H.A.t_walker.mean`; `H.B.t_walker.mean` | 141 s = 2:21; 205 s = 3:25. |
| 0:42 | `QUIET · 30 people a minute` | 30 | `headline.low_demand_30pm.size` | |
| 0:46 | `walkers save 28 s`; a large `28 s` | 28.08 | `headline.low_demand_30pm.diff_A_minus_B.t_walker.mean` | Sign flipped. |
| 0:46 | `standers: no change` | 0.22 | `headline.low_demand_30pm.diff_A_minus_B.t_stander.mean` | |
| 0:48 | `STAIRS EMPTY 14% sooner`, `WALKERS +64 s`, `STANDERS -28 s`; stamps `THE CROWD WINS`, `THE WALKERS PAY` | as above | as above | The result sheet repeats the earlier numbers. |

Numbers in the video description (the video does not show them):

| Said | Value | Key in `results.json` | How derived |
|---|---|---|---|
| 24 m high; 500 people; 40% want to walk | 24; 500; 0.4 | `H.P.rise`; `H.size`; `H.P.w` | |
| The gap is 56 s (nine runs in ten between 36 and 76 s) | 55.55; 35.56; 75.56 | `H.diff_A_minus_B.clear_s.mean`; `.p5`; `.p95` | The paired difference per run, A minus B. |
| Mean for everyone 205.0 s against 196.5 s | 205.0; 196.49 | `H.B.t_all.mean`; `H.A.t_all.mean` | |
| Quiet escalator: walking saves 28 s (38.6 s against 66.7 s); standers change by 0.2 s | 38.63; 66.72; 0.22 | `headline.low_demand_30pm.A.t_walker.mean`; `.B.t_walker.mean`; `.diff_A_minus_B.t_stander.mean` | |
| 600 s window; 6,129 against 5,755 an hour at 150 a minute; at 120 a minute 5,736 against 5,541 | 600; 6129.1; 5755.1; 5735.7; 5540.7 | `params` (arrivals); `demand_sweep_rise24.lam150_w0.4.served_ph_A` / `.served_ph_B`; `demand_sweep_rise24.lam120_w0.4.served_ph_B` / `.served_ph_A` | People who finished the ride inside the window; favours the shorter walking ride. |
| Standing wins below half walking; walking wins between half and about 60%; standing wins again above | 0.5; 0.611 | `analytic.w_window` | The crossover window for the 500-person crowd at 24 m; also `crossover.fatigue_none.rise_24`. |
| At 5 m the walker's saving is 6 s | 5.98 | `rise_sweep_stream_w40.lam30_rise5` (`t_walker_B` minus `t_walker_A`) | |
| 11% sooner for 200 people, 15% for 1,000 | 0.1114; 0.152 | `headline.crowd_N200.clear_ratio_B_over_A`; `headline.crowd_N1000.clear_ratio_B_over_A` | 1 minus the ratio. |
| Walker speed 0.6 m/s (assumed) | 0.6 | `params` (`u_mean_mps / u_sd_mps`) | |
| If 10% to 30% of standers drift, the 56 s gap falls to 23 s | 23.15 | `sensitivity_crowd500_rise24_w40.leak=0.1.diff_clear_s` (and `leak=0.3`) | Both round to 23 s. |
| At 70% compliance the gap is 40 s | 39.87 | `sensitivity_crowd500_rise24_w40.compliance=0.7.diff_clear_s` | |
| Picture: run 5, "about 200 of the 500 want to walk" | 5; 204 | `picture_run.json` (`run_number`, `n_walkers`) | See the picture run above. |

Not traced to a key: the labels, stamps, cards, chips (`WHO'S HOLDING UP THIS QUEUE?`, `BAN WALKING?`, `THE TEST`, `WALK LEFT`, `EVERYBODY STANDS`, `YOU`, `WALK`, `STAND`, `EMPTY`), the race's speed factor, and the animation are drawings, not statistics. The escalator hum and the step ticks (one per person leaving the top) are drawn from this run's exit times.

## Sources for the inputs

The model's inputs are other authors' figures or assumptions, and none of their results is used as ours. [E-numbers are the ones in `params` in `results.json`.]

- **[E2, E3]** Harrison, Kukadia, Stoneman and Dyer, *Report on Holborn Pilot for Standing on Both Sides of Escalators* (Transport for London, 6 Jan 2016): the 24 m rise of the escalator, speed 0.75 m/s, step depth 0.4 m, an assumed 40% willing to walk, assumed walker speed 0.5 m/s. Published through a Freedom of Information release (FOI-2015-1920).
- **[E5]** Davis and Dutta, "Estimation of Capacity of Escalators in London Underground" (2002): the 30 degree incline, 0.72 m/s, the occupancy and walking-space figures, and the assumed 0.6 m/s walker speed.
- **[E7]** The same paper, chart of the share walking against rise (read off a chart; approximate).
- **[E9]** Gnendiger, Chraibi and Tordeux, "Come together: A unified description of the escalator capacity", PLOS ONE 18(3):e0282599 (2023): step depth, occupancy and the entry-gap cross-check.
- **[E11]** Our own geometry: a 24 m rise at 30 degrees gives a 48 m ride, so about 67 s standing and about 36 s walking.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `picture_run.json`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
