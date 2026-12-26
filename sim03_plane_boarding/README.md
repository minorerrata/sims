# Plane boarding: does a plan beat no plan?

**Video:** "Back Row First Lost to No Plan. Every Time." (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. All pictures are drawn in code from the simulation; no image is AI-generated. The video itself is not part of this repository.

**Watch:** Not yet published.

The channel: https://www.youtube.com/@tenthousandtuesdays

A longer video on the same simulation exists but is not yet published. This README covers the Short only; the long video's numbers will be added when it is published.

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

The model leaves out families and groups, priority boarding, overhead bins that fill up, people in the wrong seat, a second door, latecomers and different walking speeds. Every input above is assumed. The size of the windows-first advantage depends on the stand-up delay, which is a guess. This is a model of a cabin, not a study of any airline, and it is not travel advice. `results.json` also holds a 30-row cabin (`long`) and audit runs used for the longer video; they are not traced here.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python sim03_plane_boarding/run.py
uv run python -I sim03_plane_boarding/tokens.py
```

`run.py` runs the 10,000 boardings per order, the 30-row cabin, the sensitivity settings and the audit runs, and rewrites `results.json`, `sens.json` and the `.npz` files. It took about 11 minutes (657 seconds) on a busy shared computer ([REPRODUCE.md](../REPRODUCE.md)). `tokens.py` then adds the derived numbers and the run-1 picture, and prints them. With `--script PATH` it instead checks every number quoted in a narration script against `results.json`. Timing fields (`runtime_s`) vary by machine; everything else is deterministic.

## Every number in the video

Times are approximate positions in the 30-second video.

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:00 | "Boarding back row first is slower than no plan at all" | 7:22 against 4:44 | `clock.back_to_front`; `clock.random` (`base.back_to_front.mean_board_s`; `base.random.mean_board_s`) | Mean boarding time over 10,000 flights. The times are in the description, not in the film. |
| 0:04 | "ten thousand times" | 10000 | `runs` | |
| 0:07 | "It lost every time." The counter: 0 to 10,000 | 0; 10000; no ties | `d12.neat_wins`; `d12.random_wins`; `d12.ties` | Flights won by back row first and by no plan, with the same passengers and bags in both. |
| 0:11 | "Twelve people standing in it. One of them is doing something. The other eleven are waiting" | 12; 1; 11 | `d12.jam_aisle`; `d12.jam_working`; `d12.jam_waiting` | Flight 1, back row first. |
| 0:26 | "DONE 4:01" | 4:01 | `clock.run1_random` | Flight 1, no plan. |

"Every time" holds for the order as defined above, with random order inside each row. We do not claim that any airline boards this way.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `sens.json`, the `.npz` files): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
