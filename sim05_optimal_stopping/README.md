# The 37% rule: flat hunting among 20 flats

**Video:** "The 37% Rule Left Us With the Last Flat 35% of the Time (10,000 Simulated Hunts)" (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. All pictures are drawn in code from the simulation; no image is AI-generated. The video itself is not part of this repository.

**Watch:** https://www.youtube.com/shorts/OGYrUkv3prc

The channel: https://www.youtube.com/@tenthousandtuesdays

## The question

You view 20 flats one at a time and must say yes or no on the spot. If you say no to the first 7 and then take the first flat better than all of those, how often do you get the best flat, and how often are you left with the last one? Is there a rule that gives a better flat on average?

## The model

20 flats arrive in random order. You can tell only whether a flat is better or worse than the ones already seen, nothing else. You cannot go back to a flat you turned down. If you say no to the first 19, you get the 20th ("stuck" with the last flat). Viewing costs nothing, nobody else takes a flat, and you know there are 20. The same hunts (flat order) are replayed under every rule (common random numbers), so comparisons are paired.

The rules (`model.py`):

- `r37`: say no to the first 7 flats whatever they are, then take the first flat better than every flat before it. The video's "the 37% rule" (37% of 20 is 7.4, so 7 flats, which is 35% of the list). `r_best` is the same cut-off, found by trying every cut-off from 0 to 19.
- `rank_rule`: the video's "lower the bar". Backward induction on the rank of each flat among those seen so far, to minimise the expected final place. For 20 flats it says no to flats 1 to 5, then takes a best-so-far flat at flats 6 to 10, one of the best two so far at 11 to 13, one of the best three at 14 and 15, then one of the best 4, 5, 7 and 10 at flats 16 to 19, and flat 20 if it gets that far. Nothing is tuned.
- Other rules in `results.json` (cut-offs 0 to 19, a rule that sees scores, flats that may be gone, an unknown number of flats) are described in the video description and are not on screen.

Parameters (from `Params` in `model.py`, as saved in `results.json` under `params`):

| Parameter | Value | Note |
|---|---|---|
| Number of flats | 20 | Assumption. Also tried at 10, 50 and 100 (1,000 hunts each). |
| Order of the flats | uniformly random | Assumption. If good flats came early or late, everything would change. |
| Cut-off for the 37% rule | 7 flats | 0.37 times 20 is 7.4, rounded down. The exact best cut-off for 20 flats is also 7. |
| Seed | 10000 | Stated in the video. |
| Hunts | 10,000 per rule | Stated in the video. |

"A good flat" in the video's last lines means one of the best five of the twenty. The picture is hunt 19, chosen by a stated rule as a worst case: the first hunt in which the 37% rule ended with the worst flat of the twenty.

## Assumptions and limits

The model leaves out price, location, commute and everything else that makes two flats hard to compare, other hunters, going back to a flat, the cost of each viewing, a deadline and changing your mind. Every input above is assumed. This is a model for curiosity, not a study of any real rental market or advice about any decision of yours.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python -I sim05_optimal_stopping/run.py
uv run python -I sim05_optimal_stopping/tokens.py
```

`run.py` runs the 10,000 hunts per rule and the sensitivity settings and rewrites `results.json`, `sens.json` and `runs_main.npz`. It took about 3 seconds on a busy shared computer ([REPRODUCE.md](../REPRODUCE.md)). `tokens.py` then adds the derived numbers, run 1 and the picture hunt (`pic`), and prints them. With `--script PATH` it instead checks every number quoted in a narration script against `results.json`. Timing fields (`runtime_s`) vary by machine; everything else is deterministic.

## Every number in the video

Times are approximate positions in the 53-second video. Percentages are stored as fractions (0.3821 is shown as 38%). Ranks run from 1 (best) to 20 (worst).

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:00 | "hunt 19 · an unlucky one" | 19 | `pic.run_number` | First hunt in which the 37% rule ended with the worst flat (zero-based index 18 in `pic.run_index`). |
| 0:00 | "BEST OF 20", "WORST OF 20"; "Of twenty flats" | 20 | `params.n` | |
| 0:00 | Ends with the worst flat, number 20 | 20 | `pic.r37_rank` | Hunt 19: the rule took flat 20, whose true place was 20th. |
| 0:08 | "SAY NO TO THE FIRST 7"; "the first seven" | 7 | `params.r37` | |
| 0:08 | "37% of 20 is 7.4, so 7 flats" | 37; 7 | `derived.target_pct`; `derived.r37` | 0.37 times 20 is 7.4 (using exactly 1/e, 7.36 in `derived.r37_unrounded`). Rounded down to 7, which is 35% of the list (`derived.r37_pct`). |
| 0:10 | "TO BEAT: FLAT 1" | 1 | `pic.best_position` | In hunt 19 the best flat of the twenty was the first one viewed. |
| 0:13 | "NO GOING BACK"; plate "20" for the last flat; "STUCK" | true | `pic.r37_stuck` | |
| 0:18 | "10,000 HUNTS"; "ten thousand times" | 10000 | `runs` | |
| 0:21 | "say no to 6 or 8 instead: worse" | 0.38; 0.3812 | `derived.p_best_r37_minus1`; `derived.p_best_r37_plus1` | Share finding the best flat at cut-offs 6 and 8, against 0.3821 at 7. The simulated gaps (0.2 and 0.1 points) are within simulation noise; "worse" rests on the exact formula: 0.3793, 0.3842 and 0.3820 (`derived.p_best_r37_minus1_exact`, `derived.r37_p_best_exact`, `derived.p_best_r37_plus1_exact`). |
| 0:22 | "THE BEST FLAT 38%" ("thirty-eight percent") | 0.3821 | `cases.r37.p_best.mean` | Share of 10,000 hunts in which the rule ended with the best flat. |
| 0:25 | "THE LAST FLAT 35%" ("In more than a third, it got stuck with the last one") | 0.3524 | `cases.r37.stuck_share` | Share of hunts in which no flat after the cut-off was better than all before, so the rule took flat 20. |
| 0:26 | "AVERAGE LAST FLAT: 11th BEST OF 20" ("Pot luck") | 10.9 | `derived.r37_stuck_mean_rank` (10.933 in `kill.k2_stuck.stuck_mean_rank`) | Mean place of the last flat in the stuck hunts, rounded to 11 (`kill.k2_stuck.stuck_median_rank` is 11). |
| 0:28 | 100 doors: 38 best, 27 later but not best, 35 last; "1 door = 100 hunts" | 38; 27; 35; 100 | `derived.waffle_best`; `derived.waffle_other`; `derived.waffle_stuck`; `derived.waffle_hunts_per_door` | Each door stands for 100 of the 10,000 hunts. |
| 0:33 | "1-5: JUST LOOK"; "Say no to five" | 5 | `derived.rank_rule_skip` | |
| 0:34 | "6-10: BEST SO FAR" | 6; 10 | `derived.rank_rule_best_from`; `derived.rank_rule_best_to` | |
| 0:36 | "FROM 11: 2nd BEST OK"; plate "11" | 11; 11 | `derived.rank_rule_top2_from`; `pic.rank_rule_pick` | In hunt 19 the rule took flat 11, the second best so far. |
| 0:41 | "AVERAGE FLAT: 3rd" ("the third-best flat") | 2.9749 | `cases.rank_rule.rank.mean` (`derived.rank_rule_mean_rank`) | Mean final place over 10,000 hunts. |
| 0:43 | "5th" ("not the fifth") | 4.9887 | `cases.r37.rank.mean` (`derived.r37_mean_rank`) | |
| 0:45 | "THE VERY BEST FLAT: 38%" | 0.3821 | `cases.r37.p_best.mean` | |
| 0:46 | "30%" for lower the bar | 0.3001 | `cases.rank_rule.p_best.mean` | |
| 0:47 | "this time: 2nd BEST OF 20" | 2 | `pic.rank_rule_rank` | |
| 0:48 | "TOP 5 OF 20: 89%" | 0.8911 | `derived.rank_rule_top5` | Share of hunts ending with one of the best five. |
| 0:50 | "on average: 11th OF 20" | 10.9 | `derived.r37_stuck_mean_rank` | As above. |
| 0:51 | "STUCK: 35% OF HUNTS" | 0.3524 | `cases.r37.stuck_share` | |

Numbers in the video description (the final cut does not show them):

| Said | Value | Key in `results.json` | How derived |
|---|---|---|---|
| Best flat in 38% of hunts (the exact figure is 38.4%) | 0.3821; 0.3842 | `cases.r37.p_best.mean`; `derived.r37_p_best_exact` | The exact figure is calculated, not simulated. |
| 7 found the best flat most often among cut-offs 0 to 19 | 7 | `derived.best_r` (`derived.exact_best_r`) | |
| Stuck in 3,524 hunts; the best flat among the first 7 | 3524 | `derived.r37_stuck_runs` | |
| The last flat averages 10.9 (11th of 20); a blind pick averages 10.5; when it did choose, 1.75; 14.7 flats viewed | 10.9; 10.5; 1.75; 14.7 | `derived.r37_stuck_mean_rank`; `derived.mean_rank_random`; `derived.r37_not_stuck_mean_rank`; `derived.r37_mean_views` | |
| With 1,000 flats the exact best cut-off is 368, a share of 0.368 (1 divided by e, 36.8%) | 368; 0.368 | `exact.asymptotic_fraction_check.p100.exact_best_r`; `exact.asymptotic_fraction_check.p100.exact_best_frac` | 1/e is 0.3679, arithmetic. |
| Lower the bar viewed 11.0 flats; reaches flat 20 in 3% of hunts | 11.0; 0.0289 | `derived.rank_rule_views`; `derived.rank_rule_reach_last` | |
| Lower the bar ended 2.97 (calculation 3.0); 37% rule 4.99 | 2.97; 3.0; 4.99 | `derived.rank_rule_mean_rank`; `derived.rank_rule_dp`; `derived.r37_mean_rank` | |
| Bottom half in 2% of hunts against 19%; best five in 89% against 71% | 0.0155; 0.187; 0.8911; 0.7114 | `derived.rank_rule_bottom_half`; `derived.r37_bottom_half`; `derived.rank_rule_top5`; `derived.r37_top5` | |
| In 19 hunts out of 20, the 7th-best flat or better; for the 37% rule, the 18th | 7.0; 18.0 | `derived.rank_rule_p95_rank`; `derived.r37_p95_rank` | 95th percentile of the final place. |
| Lower the bar found the very best flat in 30% | 0.3001 | `cases.rank_rule.p_best.mean` | |
| Better flat in 29% of hunts, worse in 29%, the same in 41% | 0.2948; 0.2919; 0.4133 | `paired.rank_rule_vs_r37.share_a_better`; `paired.rank_rule_vs_r37.share_b_better`; `paired.rank_rule_vs_r37.share_tie` | `a` is lower the bar, `b` the 37% rule. |
| In the 3,524 stuck hunts, lower the bar was better in 84%, averaging 3.5 | 0.8365; 3.5 | `derived.rank_rule_better_when_r37_stuck`; `derived.rank_rule_when_r37_stuck_mean_rank` | |
| Hunt 19: the 37% rule ended with the worst flat in 176 hunts (1.8%); the first stuck hunt is hunt 2 | 176; 0.0176; 2 | `pic.worst_runs`; `pic.worst_share`; `pic.first_stuck_run_number` | |
| Hunt 19's flats in order, by true place | 1, 18, 6, 9, 17, 3, 4, 13, 11, 8, 2, 14, 7, 19, 5, 15, 12, 10, 16, 20 | `pic.ranks_in_order` | |
| 10, 50 and 100 flats: best-flat chance 39.8%, 37.4%, 37.1% (exact); stuck 35% to 40% | 0.3983; 0.3743; 0.3710; 0.35; 0.4 | `derived.sens_r37_p_best_exact_n10`; `derived.sens_r37_p_best_exact_n50`; `derived.sens_r37_p_best_exact_n100`; `derived.sens_stuck_r37_exact_lo`; `derived.sens_stuck_r37_exact_hi` | |
| Average flat for the 37% rule 3.2, 9.6, 20.6; lower the bar 2.5, 3.4, 3.6 | 3.2; 9.6; 20.6; 2.5; 3.4; 3.6 | `derived.sens_rank_r37_n10`; `derived.sens_rank_r37_n50`; `derived.sens_rank_r37_n100`; `derived.sens_rank_rule_n10`; `derived.sens_rank_rule_n50`; `derived.sens_rank_rule_n100` | |
| Bottom-half endings 16% to 21% for the 37% rule, 0% to 6% for lower the bar | 0.162; 0.211; 0.0; 0.059 | `derived.sens_bottom_half_r37_lo`; `derived.sens_bottom_half_r37_hi`; `derived.sens_bottom_half_rank_rule_lo`; `derived.sens_bottom_half_rank_rule_hi` | |
| If you could see a score for every flat, the best rule finds the best flat in about 59% | 0.5988 | `cases.full_info.p_best.mean` | Scores assumed uniform between 0 and 1. |
| If a flat has gone 1 time in 4 (or 1 in 2): best cut-off 6 (or 5), chance of best flat 33.5% (or 27.3%) | 6; 5; 0.335; 0.2725 | `derived.p75_best_r`; `derived.p50_best_r`; `derived.p75_p_best_exact`; `derived.p50_p_best_exact` | Exact figures. |
| Number of flats unknown, looking for the first 37% of the time: best flat 37% | 0.3725 | `poisson.inv_e.p_best` | Flats arrive at random (Poisson) with an average of 20. |
| Among plain cut-offs the best average flat comes from saying no to 3 (4.19) | 3; 4.19 | `derived.rank_best_r`; `derived.rank_best_r_mean_rank` | |

Not traced to a key: the question marks, gauges, door colours and the "TO LET", "NO", "YES", "STUCK" and "BAD LUCK?" labels, the "RISK THE LAST FLAT" line, the flat numbers on the plates, and the "better flat" axis are animation or labels, not statistics. The name "37% rule" is the common name of a well-known result; its figure of 1 divided by e is arithmetic that the exact formula in `exact` reproduces. No outside figures are used.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `sens.json`, `runs_main.npz`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
