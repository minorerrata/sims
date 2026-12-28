# Plane boarding: does a plan beat no plan?

**Video:** "Back Row First Lost to No Plan. Every Time." (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. All pictures are drawn in code from the simulation; no image is AI-generated. The video itself is not part of this repository.

**Watch the long film:** "We Boarded a Plane 10,000 Times. Back Row First Lost Every Time." <https://www.youtube.com/watch?v=2G0PcRCDSHg>

**The Short:** not yet published.

The channel: https://www.youtube.com/@tenthousandtuesdays

This README covers both videos on this simulation. Where it says "the video" without more, it means the Short; the long film's numbers have [their own table](#every-number-in-the-long-film).

## The question

Does boarding a plane back row first get everyone seated sooner than letting people board in a random order? The Short compares two orders: back row first, one row at a time, against no plan. The repository also holds the other orders and the runs without bags.

## The model

A small plane: 12 rows of 6 seats (three seats each side of one aisle), 72 passengers, one door at the front, every seat sold. Time moves in one-second steps. Each passenger enters the aisle when the cell by the door is free, walks forward one row at a time, stows a bag at their row, lets any seated neighbour between them and their seat stand up and step out, and sits. Boarding time is the moment the last passenger is seated. The same passengers, bags and random draws are replayed under every boarding order (common random numbers), so comparisons between orders are paired.

The six boarding orders (`model.py`):

- `random`: no plan. The video's "no plan".
- `blocks`: three zones of four rows, back zone first, random order inside a zone. Not in the Short.
- `back_to_front`: row by row from the back, in random order within each row. The video's "back row first" and "the plan".
- `front_to_back`: row by row from the front.
- `wilma`: window seats first, then middles, then aisles ("windows, middles, aisles").
- `steffen`: window seats first, every second row, one side then the other, starting from the back; then the rows skipped; then middles; then aisles. The order proposed in Steffen (2008). Not in the Short.

Parameters (from `Params` in `model.py`, as saved in `results.json` under `params`):

| Parameter | Value | Note |
|---|---|---|
| Rows by seats per row | 12 by 6 (72 passengers) | Stated in the video description. |
| Walking pace | 1 second per row | Assumption (the 2012 test paper states the same figure as its own assumption). |
| Time to stow a bag | mean 5 seconds, gamma distribution (shape 2) | Mean taken from Steffen and Hotchkiss (2012); the spread is an assumption. |
| Stand-up delay | 5 seconds for each seated neighbour who must stand | Assumption. Tried at 0, 2 and 10 seconds in the sensitivity runs. |
| Door | one passenger per second at most | Assumption. |
| Zone size for `blocks` | 4 rows (3 zones) | Assumption. |
| Passengers moved in the "catch" test | 10% (7 of 72) | Assumption. |
| Seed | 10000 | Stated in the video. |
| Runs | 10,000 per order | Stated in the video. 1,000 per sensitivity setting. |

All the assumed values were fixed before any run and were not tuned. The picture is flight 1 (the first of the 10,000); the quick re-runs under the counter are flights 2 to 8.

## Assumptions and limits

The model leaves out families and groups, priority boarding, overhead bins that fill up, people in the wrong seat, a second door, latecomers and different walking speeds. Every input above is assumed. The size of the windows-first advantage depends on the stand-up delay, which is a guess. This is a model of a cabin, not a study of any airline, and it is not travel advice. `results.json` also holds a 30-row cabin (`long`) and audit runs. The long film uses some of the audit runs; they are traced below.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python sim03_plane_boarding/run.py
uv run python -I sim03_plane_boarding/tokens.py
```

`run.py` runs the 10,000 boardings per order, the 30-row cabin, the sensitivity settings and the audit runs, and rewrites `results.json`, `sens.json` and the `.npz` files. It took about 11 minutes (657 seconds) on a busy shared computer ([REPRODUCE.md](../REPRODUCE.md)). `tokens.py` then adds the derived numbers and the run-1 picture, and prints them. With `--script PATH` it instead checks every number quoted in a narration script against `results.json`. Timing fields (`runtime_s`) vary by machine; everything else is deterministic.

## Every number in the Short

Times are approximate positions in the 30-second video.

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:00 | "Boarding back row first is slower than no plan at all" | 7:22 against 4:44 | `clock.back_to_front`; `clock.random` (`base.back_to_front.mean_board_s`; `base.random.mean_board_s`) | Mean boarding time over 10,000 flights. The times are in the description, not in the film. |
| 0:04 | "ten thousand times" | 10000 | `runs` | |
| 0:07 | "It lost every time." The counter: 0 to 10,000 | 0; 10000; no ties | `d12.neat_wins`; `d12.random_wins`; `d12.ties` | Flights won by back row first and by no plan, with the same passengers and bags in both. |
| 0:11 | "Twelve people standing in it. One of them is doing something. The other eleven are waiting" | 12; 1; 11 | `d12.jam_aisle`; `d12.jam_working`; `d12.jam_waiting` | Flight 1, back row first. |
| 0:26 | "DONE 4:01" | 4:01 | `clock.run1_random` | Flight 1, no plan. |

"Every time" holds for the order as defined above, with random order inside each row. We do not claim that any airline boards this way.

## Every number in the long film

Times are approximate positions in the film (4 minutes 48 seconds). All means are over 10,000 flights.

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:03 | "10,000 times" | 10000 | `runs` | Per boarding order. |
| 0:15 to 0:20 | 12 rows, 6 seats across, 72 passengers | 12; 6; 72 | `params` | |
| 0:27 to 0:44 | 1 second per row; about 5 seconds for a bag; 5 seconds for each neighbour who gets up | 1; 5; 5 | `params` | Inputs, see the table of parameters. |
| 0:53 | First passenger seated after "14 seconds" | 14 | `d12.first_seated_s` | Flight 1, back row first. |
| 0:57 | "a 10-second bag" | 10 | `d12.second_stow_s` | Flight 1, second passenger. |
| 1:01 to 1:08 | 12 in the aisle, one doing something, 11 rows of empty seats | 12; 1; 11 | `d12.jam_aisle`; `d12.jam_working`; `d12.jam_rows_empty` | Flight 1, back row first. |
| 1:17 | "65 seconds in the aisle, to walk 9 rows" | 65; 9 | `d12.you_aisle_s_neat`; `d12.you_row_number` | The yellow passenger, flight 1, back row first. |
| 1:22 | "6:40" | 6:40 | `clock.run1_back_to_front` | Flight 1. |
| 1:37 | "3 going up at once. Then 5" | 3; 5 | `d12.random_early_lifting`; `run1.random_max_lifting` | Bags being stowed at the same moment, flight 1, random order. |
| 1:41 | "17 seconds in the aisle" | 17 | `d12.you_aisle_s_random` | The same passenger, random order. |
| 1:45 | "4:01" | 4:01 | `clock.run1_random` | Flight 1. |
| 2:05 | Back row first "7:22" | 7:22 | `clock.back_to_front` | Mean. |
| 2:08 | Random "4:44" | 4:44 | `clock.random` | Mean. |
| 2:15 | "All of them" | 10000; no ties | `d12.random_wins`; `d12.ties` | Paired flights won by random. |
| 2:17 | "still lost by over a minute" | 63 s | `d12.closest_gap_s` | The closest of the 10,000 flights. |
| 2:26 | Zones "5:29" | 5:29 | `clock.blocks` | Mean. |
| 2:29 | "96 flights in a hundred" | 0.9568 | `paired.random_vs_blocks.share_a_faster` | |
| 2:48 | "over 2 and a half minutes" | 158.14 s | `paired.random_vs_back_to_front.mean_b_minus_a_s` | Mean paired gap, with bags. |
| 2:51 | "24 seconds" | 23.69 s | `paired.nobags_random_vs_back_to_front.mean_b_minus_a_s` | The same gap without bags. |
| 3:22 | "2:17" | 2:17 | `clock.run1_steffen` | Flight 1, Steffen's order. |
| 3:25 | "2:38", the fastest order we tried | 2:38 | `clock.steffen` | Mean. |
| 3:39 | "Their random took 4:44" | 4:44 | `clock.s2_random` | Not ours: one timed trial in Steffen and Hotchkiss (2012). |
| 3:56 | Each row sorted as well: "5:18" | 5:18 | `audit.base.clock.back_to_front_ordered` | Mean. Random was faster in 89% of flights (`audit.base.paired.random_vs_back_to_front_ordered.share_a_faster`). |
| 4:16 | Slow door, real-flight bag times: "still lost every flight" | 1.0; 9:51 against 16:32 | `audit.real.paired.random_vs_back_to_front.share_a_faster`; `audit.real.clock` | |

**Where the result does not hold.** With the slow door but our quick bags (`audit.slow`), zones draw level with random (random faster in 43% of flights), and back row first with each row sorted window seat first beats random (random faster in 11%). Back row first in random order within the row still loses, in more than 99% of flights.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `sens.json`, the `.npz` files): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
