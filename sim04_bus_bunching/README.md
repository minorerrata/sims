# Bus bunching: would one more bus fix it, or making buses wait?

**Video:** "Why Buses Arrive in Pairs. One More Bus Barely Helped." (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. All pictures are drawn in code from the simulation; no image is AI-generated. The video itself is not part of this repository.

**Watch:** <https://www.youtube.com/shorts/Mvl_2r6QY84>

The channel: https://www.youtube.com/@tenthousandtuesdays

## The question

Six buses on a loop start evenly spaced and then clump together. Does adding a seventh bus fix it, or does making buses wait for a gap ahead?

## The model

A circular route of 20 stops and 6 buses, timetabled 8 minutes apart, all running one way. Passengers arrive at random at each stop and board in order. A bus cannot overtake the bus ahead. Nothing breaks down: the only disturbances are the random arrivals and small random differences in driving time. The same arrivals and driving times are replayed under every case (common random numbers), so the comparisons are paired.

The cases (`model.py`):

- `none`: buses leave when they have finished loading. The video's "leave it" and "6 buses".
- `extra_bus`: the same, with 7 buses on the same route. The video's "1 · add a bus".
- `headway_hold`: at 4 of the 20 stops (every fifth stop), a bus may not leave sooner than 95% of the scheduled gap (7.6 minutes, 7:36) after the bus ahead left that stop, holding at most 15 minutes. The video's "make buses wait" and "hold back".
- `schedule_hold`: at the same 4 stops, a bus may not leave before its timetable time. Named in the video description only.

Parameters (from `Params` in `model.py`, as saved in `results.json` under `params`):

| Parameter | Value | Note |
|---|---|---|
| Stops; buses | 20; 6 (7 for the extra-bus case) | Assumption. |
| Scheduled gap between buses | 8 minutes (timetable lap 48 minutes) | Assumption. |
| Spare time in the timetable | 10% (free-running lap 43.2 minutes) | Assumption. Holding can only use this. |
| Passenger arrivals | 0.5 per minute at each stop (Poisson) | Assumption. |
| Chance of getting off at each stop | 0.1 | Assumption (an average ride of 10 stops). |
| Time to board; to get off; for the doors | 2.5 seconds each; 1 second each; 5 seconds | Assumption. |
| Capacity; "crowded" | 80 passengers; 60 or more | Assumption. |
| Spread of driving time | coefficient of variation 0.12 per stop to stop | Assumption. |
| Hold stops | 4 (every 5th stop) | Assumption. |
| Hold target (`headway_hold`) | 95% of the 8-minute gap, 7.6 minutes | Assumption. |
| Hold cap | 900 seconds | Assumption. |
| Warm-up; measured period | 30 minutes; 180 minutes | Waits are counted only in the measured period. |
| "Bunched" | two buses closer than a quarter of the even spacing, about 2 minutes | Definition (`params.bunch_frac`, `params.bunch_threshold_min`). |
| Seed | 10000 | Stated in the video. |
| Runs | 10,000 per case | Stated in the video. 1,000 per sensitivity setting. |

All values were fixed before any run and were not tuned. "You" in the opening are chosen by a rule, not by eye: the passenger with the longest wait among those whose bus was followed by at least two more within a minute. The picture is run 1 (the first of the 10,000), a worse day than average.

## Assumptions and limits

The model leaves out an end of the line where buses could be re-spaced, traffic lights and other traffic, rush hours, busier and quieter stops, overtaking, buses skipping stops, passengers who walk away or wait for the emptier bus behind, breakdowns, and what holding costs an operator. Every input above is assumed. It makes no claim about which of the two holding rules is better. This is a model of a route, not a study of any real operator or city, and it is not advice to anyone who runs buses.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python sim04_bus_bunching/run.py
uv run python -I sim04_bus_bunching/tokens.py
```

`run.py` runs the 10,000 runs per case and the sensitivity settings and rewrites `results.json`, `sens.json` and `runs_main.npz`. It took about 4 minutes (255 seconds) on a busy shared computer ([REPRODUCE.md](../REPRODUCE.md)). `tokens.py` then adds the derived numbers, run 1 and the picture details (`pic`), and prints them. With `--script PATH` it instead checks every number quoted in a narration script against `results.json`. Timing fields (`runtime_s`) vary by machine; everything else is deterministic.

## Every number in the video

Times are approximate positions in the 54-second video. Percentages are stored as fractions or as percentages as noted; times in minutes and seconds are stored as seconds and as `clock` text. Keys containing a `|` are written exactly as stored.

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:00 | "run 1: a bad day" | 8.54 | `run1.none_wait_min` | Run 1's average wait in minutes, against 6.84 over all runs (`derived.none_wait_min`). |
| 0:01 | "YOU WAITED 14:19" | 859 | `pic.you_wait_s` (`clock.you_wait`) | Wait of "you" in run 1, in seconds. |
| 0:02 | "4 BUSES", "in 50 seconds" ("then four at once") | 4; 50 | `pic.pack_size`; `pic.pack_span_s` | Buses reaching "your" stop after the wait, and the time they span. |
| 0:07 | "START: EVENLY SPACED"; six buses | 6 | `params.buses` | |
| 0:16 | "BUNCHED: 35 of 35" (runs 1 to 35) | 35; true | `pic.grid_runs`; `pic.grid_all_bunched` | |
| 0:18 | "10,000 of 10,000 RUNS BUNCHED"; "Ten thousand runs"; "bunched in every one" | 10000; 1.0 | `runs`; `cases.none.any_bunch_ever.mean` | Share of runs in which buses bunched at some point in the measured period: 1.0. |
| 0:18 | "bunched = within about 2 min" | 2.0 | `params.bunch_threshold_min` | A quarter of the even spacing. |
| 0:25 | "+1 BUS", "7 BUSES" | 7 | `params.extra_bus_buses` | |
| 0:29 | "6 BUSES 6:51"; "nearly seven minutes" | 410.65 | `cases.none.mean_wait_s.mean` (`clock.none_wait`) | Mean wait in seconds over 10,000 runs. |
| 0:32 | "7 BUSES +17%" | 16.7 | `derived.fleet_increase_pct` | One bus in six, in percent. |
| 0:32 | "7 BUSES 6:23" | 383.04 | `cases.extra_bus.mean_wait_s.mean` (`clock.extra_bus_wait`) | |
| 0:32 | "-28 s" ("fell by twenty-eight seconds") | 27.60 | `paired.extra_bus_vs_none|mean_wait_s.mean_b_minus_a` | Mean paired difference in seconds, 6 buses minus 7 buses. |
| 0:34 | "CHECKPOINT" | 4 | `params.timepoints` | Four hold stops. |
| 0:38 | "BUNCHED: 0 of 6" | 0; 6 | `pic.recap_bunched_buses_headway_hold`; `params.buses` | Buses bunched at the end of run 1 under holding. |
| 0:40 | "2 h 52" (the service clock when "you" arrive) | 2:52 | `clock.you_arrive` (`pic.you_arrive_s`) | 10348 seconds into the day. |
| 0:40 | "AVERAGE WAIT ... over 3 hours of service" | 3.0 | `derived.hours_measured` | |
| 0:40 | "LEAVE IT 6:51" | 410.65 | `cases.none.mean_wait_s.mean` | |
| 0:41 | "HOLD BACK 3:27" | 206.86 | `cases.headway_hold.mean_wait_s.mean` (`clock.headway_hold_wait`) | |
| 0:42 | "-50%" ("fell by half") | 49.6 | `derived.wait_cut_pct_headway` | Percentage cut in mean wait, holding against leaving it. |
| 0:45 | "WAIT + RIDE: LEAVE IT 29:24" | 1764.10 | `cases.none.trip_s.mean` (`clock.none_trip`) | Mean trip (wait plus ride) in seconds. |
| 0:45 | "HOLD BACK 26:28" | 1588.16 | `cases.headway_hold.trip_s.mean` (`clock.headway_hold_trip`) | |
| 0:48 | "-2:56" ("three minutes shorter") | 175.93 | `paired.headway_hold_vs_none|trip_s.mean_b_minus_a` (`clock.trip_cut_headway`) | Mean paired difference in seconds. |
| 0:49 | Closing card: leave it 6:51; +1 bus 6:23 (-28 s); hold back 3:27 (-50%) | 410.65; 383.04; 27.60; 206.86; 49.6 | as above | |

Numbers in the video description (the final cut does not show them):

| Said | Value | Key in `results.json` | How derived |
|---|---|---|---|
| Run 1's average wait 8.54 minutes against 6.84 | 8.54; 6.84 | `run1.none_wait_min`; `derived.none_wait_min` | |
| Route inputs: 20 stops, 6 buses, 8 minutes apart, 0.5 a minute, 0.1 chance of getting off, 12% spread | 20; 6; 8.0; 0.5; 0.1; 0.12 | `params.n_stops`; `params.buses`; `params.headway_min`; `params.lam_per_min`; `params.alight_p`; `params.cv` | |
| Boarding 2.5 s, getting off 1 s, doors 5 s, 80 to a bus, 10% spare time | 2.5; 1.0; 5.0; 80; 0.1 | `params.board_s`; `params.alight_s`; `params.door_s`; `params.cap`; `params.slack` | |
| Typical first bunch 74 minutes in | 74.0 | `derived.none_t_first_min` | Median over runs. |
| Left alone the wait was 1.71 times 4 minutes | 1.71; 4.0 | `derived.none_wait_ratio`; `derived.half_headway_min` | |
| Waits rising from 3.4 minutes in the first half hour to 10.8 in the last | 3.381; 10.813 | `derived.wait_first_half_hour_min`; `derived.wait_last_half_hour_min` | |
| Seven beat six in 66% of paired runs; bunch on the route 80% of the time against 73% | 0.6626; 0.7982; 0.7330 | `derived.extra_vs_none_share`; `derived.extra_bunch_time_share`; `derived.none_bunch_time_share` | |
| Hold: 7 minutes 36 seconds; held at 80% of visits; hold averaging 42 seconds | 7.6; 0.8035; 42.0 | `params.hold_target_min`; `derived.headway_hold_share_tp`; `derived.headway_mean_hold_s` | |
| Holding lowered the wait in every one of the 10,000 paired runs; no run bunched | 1.0; 0.0 | `derived.headway_beats_none`; `cases.headway_hold.any_bunch_ever.mean` | |
| A lap takes 46.2 minutes instead of 44.7; the ride is 28 seconds longer | 46.2; 44.7; 28.0 | `derived.headway_loop_min`; `derived.none_loop_min`; `derived.ride_rise_s_headway` | |
| Trip 26:28 against 29:24, shorter in 98% of runs | 0.9833 | `derived.headway_trip_beats_none` | |
| Timetable holding: wait 3:31, trip 27:24 | 211.09; 1643.73 | `cases.schedule_hold.mean_wait_s.mean`; `cases.schedule_hold.trip_s.mean` | |
| Twelve settings (11 changes plus the base case), 1,000 runs each; same order in all | 12; true | `derived.sens_settings`; `derived.sens_same_wait_order` | |
| Holding shortened the wait by 2.0 to 5.4 minutes and the trip by 1.1 to 5.6 minutes, in at least 77% of runs | 2.0; 5.4; 1.1; 5.6; 0.772 | `derived.sens_wait_cut_headway_min_lo`; `derived.sens_wait_cut_headway_min_hi`; `derived.sens_trip_gain_headway_min_lo`; `derived.sens_trip_gain_headway_min_hi`; `derived.sens_hold_beats_none_trip_min` | |
| The extra bus saved 0.3 to 0.6 minutes; left alone, the wait was 1.4 to 2.2 times the even-spacing wait; bunching in at least 99.3% of runs | 0.3; 0.6; 1.383; 2.185; 0.993 | `derived.sens_extra_gain_min_lo`; `derived.sens_extra_gain_min_hi`; `derived.sens_none_ratio_min`; `derived.sens_none_ratio_max`; `derived.sens_bunch_runs_min` | |
| "You" arrive 10 seconds after a bus leaves, wait 14:19; the first of 4 buses leaves with 77 of 80 places taken; the three behind carry 16 | 10; 859; 77; 16 | `pic.you_missed_by_s`; `pic.you_wait_s`; `pic.pack_load_1`; `pic.pack_followers_load` | |
| Same moment: 2:52 with seven buses, 2:58 held | 172; 178 | `pic.you_wait_extra_bus_s`; `pic.you_wait_headway_hold_s` | |
| The 35 small rings: first bunches between 37 and 107 minutes | 37; 107 | `pic.grid_first_bunch_min_lo`; `pic.grid_first_bunch_min_hi` | |
| Buses in threes: of passengers who waited more than 8 minutes, 72% boarded a bus with another within 2 minutes behind, 24% with two more | 0.7239; 0.2443 | `derived.threes_long_followed2`; `derived.threes_long_followed3` | |
| 17% of departures crowded; 38% of passengers boarded a crowded bus | 0.1715; 0.3762 | `derived.crowd_bus_share`; `derived.crowd_pax_share` | |

Not traced to a key: the playback speeds (x16, x37, x206, x1710), the labels ("YOU", "PICKED UP", "GAP", "HOLD", "STILL BUNCHED", "SLOWER", "THIS IS BUNCHING", and the "1 · ADD A BUS" and "2 · MAKE BUSES WAIT" cards) and the drawn bus positions are animation, not statistics; no number is printed in the "why they bunch" scene, and the run-1 values it was drawn from are in `pic.mech_*`. The route is a made-up one, not any real route. No outside figures are used.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `sens.json`, `runs_main.npz`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
