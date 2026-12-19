# Plane boarding: does a plan beat no plan?

**Video:** "Back Rows First Loses to No Plan: 10,000 Simulated Boardings" (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. All pictures are drawn in code from the simulation; no image is AI-generated. The video itself is not part of this repository.

**Watch:** Not yet published.

The channel: https://www.youtube.com/@tenthousandtuesdays

A longer video on the same simulation exists but is not yet published. This README covers the Short only; the long video's numbers will be added when it is published.

## The question

Does boarding a plane back rows first get everyone seated sooner than letting people board in a random order? What happens with no bags, and what is the fastest order the model can find?

## The model

A small plane: 12 rows of 6 seats (three seats each side of one aisle), 72 passengers, one door at the front, every seat sold. Time moves in one-second steps. Each passenger enters the aisle when the cell by the door is free, walks forward one row at a time, stows a bag at their row, lets any seated neighbour between them and their seat stand up and step out, and sits. Boarding time is the moment the last passenger is seated. The same passengers, bags and random draws are replayed under every boarding order (common random numbers), so comparisons between orders are paired.

The six boarding orders (`model.py`):

- `random`: no plan. The video's "no plan".
- `blocks`: three zones of four rows, back zone first, random order inside a zone. The video's "the plan" and "back rows first".
- `back_to_front`: strictly row by row from the back (a long-video comparison; named in the video description).
- `front_to_back`: row by row from the front.
- `wilma`: window seats first, then middles, then aisles ("windows, middles, aisles").
- `steffen`: window seats first, every second row, one side then the other, starting from the back; then the rows skipped; then middles; then aisles. The order proposed in Steffen (2008), the video's "windows first".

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

All the assumed values were fixed before any run and were not tuned. "You" in the picture are the passenger who stands still longest in the plan's run 1, chosen by that rule. The picture is run 1 (the first of the 10,000).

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

Times are approximate positions in the 49-second video. Percentages are stored as fractions (0.9568 is shown as 96%); times shown as minutes and seconds are stored as seconds and as `clock` text.

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:03 | "seed 10000 · run 1 of 10,000" | 10000; 0 | `seed`; `run1.run_index` | Run 1 is zero-based index 0. |
| 0:06 | "10,000" | 10000 | `runs` | |
| 0:07 | "DONE 4:01" (no plan, run 1) | 241 | `run1.random_board_s` (`clock.run1_random`) | Boarding time in run 1, in seconds. |
| 0:09 | "No plan won. 96 flights in a hundred." "NO PLAN 96%" | 0.9568 | `paired.random_vs_blocks.share_a_faster` | Share of the 10,000 paired flights in which no plan finished sooner than the plan. |
| 0:10 | "THE PLAN 4%" | 0.0387 | `paired.random_vs_blocks.share_b_faster` | Share in which the plan was sooner. |
| 0:10 | "TIE 0.45%" | 0.0045 | `paired.random_vs_blocks.share_tie` | |
| 0:13 | "The plan sends 24 people to 4 rows" | 24; 4 | `derived.block_size`; `params.block_rows` | 72 passengers in 3 zones is 24 per zone; a zone is 4 rows. |
| 0:14 | "8 ROWS EMPTY" | 8 | `derived.rows_idle` | 12 rows less the zone's 4. |
| 0:20 | "DONE 2:27" (no plan, no bags, run 1) | 147 | `run1.nobags_random_board_s` (`clock.run1_nobags_random`) | |
| 0:20 | "DONE 2:28" (the plan, no bags, run 1) | 148 | `run1.nobags_blocks_board_s` (`clock.run1_nobags_blocks`) | |
| 0:20 | "WITH BAGS +45 s" (the plan is slower by, mean of 10,000 flights) | 44.71 | `paired.random_vs_blocks.mean_b_minus_a_s` | Mean paired difference, plan minus no plan, in seconds. |
| 0:20 | "NO BAGS +5 s" | 5.17 | `paired.nobags_random_vs_blocks.mean_b_minus_a_s` | Same, with no bags. |
| 0:26 | "FASTEST OF 6 ORDERS TRIED" | 6 | `derived.policies` | |
| 0:30 | "DONE 2:17" (windows first, run 1) | 137 | `run1.steffen_board_s` (`clock.run1_steffen`) | |
| 0:31 | "NO PLAN 4:44" | 284.09 | `base.random.mean_board_s` (`clock.random`) | Mean boarding time over 10,000 flights, seconds. |
| 0:31 | "THE PLAN 5:29" | 328.8 | `base.blocks.mean_board_s` (`clock.blocks`) | |
| 0:31 | "WINDOWS FIRST 2:38"; "about half the plan's time" | 157.69; 0.48 | `base.steffen.mean_board_s` (`clock.steffen`); `derived.steffen_over_blocks` | The ratio is windows first divided by the plan, 157.69 / 328.8. |
| 0:33 | "ONE REAL TEST, 2012": 3:36 against 6:54 | 216; 414 | `rank.s2_measured_s.steffen`; `rank.s2_measured_s.blocks` (`clock.s2_steffen`, `clock.s2_blocks`) | Not simulation results. The 2012 test measured them (Steffen and Hotchkiss), with 72 people in a mock cabin; its zones boarded in a different order from ours. |
| 0:36 | "72 people · 1 exact order" | 72 | `params.passengers` | |
| 0:36 to 0:38 | Positions "14", "38", "62" for the three people in "your" row | 14; 38; 62 | `pic.row_place_window`; `pic.row_place_middle`; `pic.row_place_aisle` | Place of each of the three in the windows-first queue of 72, in run 1. |
| 0:42 | "YOUR ROW: 3 separate trips" | 3 | `derived.seats_per_side` | The three seats on one side of the aisle board in three separate waves. |

Numbers in the video description (the final cut does not show them):

| Said | Value | Key in `results.json` | How derived |
|---|---|---|---|
| No bags: the plan only 5 seconds slower (3%, down from 16%) | 5.17; 3.44; 15.74 | `nobags_gap.nobags_blocks_minus_random_s`; `derived.nobags_gap_pct`; `derived.base_gap_pct` | Gap as a percentage of the no-plan mean time. |
| No bags: no plan wins 64% of flights | 0.6391 | `paired.nobags_random_vs_blocks.share_a_faster` | |
| Run 1: no plan 4:01, the plan 4:51; without bags 2:27 and 2:28; windows first 2:17 | 241; 291; 147; 148; 137 | `run1.random_board_s`; `run1.blocks_board_s`; `run1.nobags_random_board_s`; `run1.nobags_blocks_board_s`; `run1.steffen_board_s` | |
| Moving 7 of the 72 to the wrong place: 12% longer, still 38% faster than no plan | 7; 11.77; 37.96 | `swap10_penalty.swapped_passengers`; `swap10_penalty.steffen_pct`; `swap10_penalty.steffen_swap10_vs_random_mean_pct` | The last is stored as a negative percentage change against no plan. |
| With stowing at half or double, or stand-up delay at 0, 2 or 10 seconds: no plan beat the plan in 88% to 98% of flights | 0.879; 0.983 | `derived.random_beats_blocks_sens_min`; `derived.random_beats_blocks_sens_max` | Over the sensitivity settings in `sens.json` and `sensitivity.settings` (1,000 flights each). |
| Windows first took 0.37 to 0.66 of the plan's time across those settings; 0.58 at 2 seconds | 0.369; 0.662; 0.58 | `derived.steffen_over_blocks_sens_min`; `derived.steffen_over_blocks_sens_max`; `derived.steffen_over_blocks_shuffle2` | |
| The ranking of the five orders tested in the 2012 paper did not change across settings | the same order in every setting | `sensitivity.results.<setting>.order_five` | Same list of five orders in all six settings. |
| Comparison with the real test: random 4:44 there as here; zones 6:54 there; windows first 3:36 there; windows, middles, aisles 3:24 here and 4:13 there; 0.52 | 4:44; 6:54; 3:36; 3:24; 4:13; 0.52 | `clock.s2_random`; `clock.s2_blocks`; `clock.s2_steffen`; `clock.wilma`; `clock.s2_wilma`; `derived.steffen_over_blocks_s2` | The `s2` values are the 2012 paper's measurements, not simulated. |
| Ranking agrees with the real test in 9 of 10 pairs; strict back-to-front 7:22 here and 6:11 there | 9; 442.23; 371 | `check.concordant_pairs_s2`; `base.back_to_front.mean_board_s` (`clock.back_to_front`); `rank.s2_measured_s.back_to_front` (`clock.s2_back_to_front`) | |
| Zones: 5:29 here and 6:54 there; fastest 2:38 here and 3:36 there | 328.8; 414; 157.69; 216 | `base.blocks.mean_board_s`; `rank.s2_measured_s.blocks`; `base.steffen.mean_board_s`; `rank.s2_measured_s.steffen` | |
| Windows, middles, aisles 3:24 | 204.02 | `base.wilma.mean_board_s` | |
| 45 seconds saved by no plan | 44.71 | `paired.random_vs_blocks.mean_b_minus_a_s` | |

Not traced to a key: the on-screen playback speeds (x53, x30, x196, x38, x39), the "BAG", "YOU", "waiting", "1st", "2nd", "3rd", "APPROVED", "BAGS DELETED" and "STUCK IN THE AISLE" labels, and the queue numbers 1 to 72 are animation or labels, not statistics. The 2008 order (Steffen) and the 2012 test (Steffen and Hotchkiss) are cited from their papers in the video description (J. H. Steffen, "Optimal boarding method for airline passengers", Journal of Air Transport Management 14, 2008, 146-150, https://arxiv.org/abs/0802.0733; J. H. Steffen and J. Hotchkiss, "Experimental test of airplane boarding methods", Journal of Air Transport Management 18, 2012, 64-67, https://arxiv.org/abs/1108.5211). The 2012 figures above are those papers' measurements as stored in `results.json`, not computed here.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `sens.json`, the `.npz` files): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
