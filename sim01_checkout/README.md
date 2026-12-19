# Checkout queues: one big queue, or a line at every till?

**Video:** "Is One Big Queue Fairer? Or Faster? We Ran It 10,000 Times." (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. The opening illustration, the till and the trolley sprites are AI-generated. None of these is part of this repository.

**Watch:** https://www.youtube.com/shorts/2OBC11H6KMA

The channel: https://www.youtube.com/@tenthousandtuesdays

## The question

Is one long "snake" queue feeding every till fairer than a separate line at each till? Is it faster?

## The model

A supermarket with five tills is opened 120 simulated minutes at a time, 10,000 times. Shoppers arrive at random. Each has a basket that takes a random time to serve. The same shoppers and baskets are replayed under four ways of queueing (common random numbers), so the comparison between ways is paired.

The four queue policies (`model.py`):

- `random`: pick a line at random and stay in it.
- `shortest`: join the line with the fewest people and stay in it. Ties are broken at random. The video calls this "separate lines".
- `jockey`: join the shortest line. When a till frees up, the person at the back of any line that is two or more people longer moves across. The video calls this "separate lines, with switching".
- `shared`: one snake line feeding every till, first come, first served.

Parameters (from `Params` in `model.py`, as saved in `results.json` under `params`):

| Parameter | Value | Note |
|---|---|---|
| Tills | 5 | Stated in the video ("5 tills"). |
| Mean service time (basket) | 2.5 minutes per shopper | Assumption. |
| Service-time spread | gamma distribution, coefficient of variation 1.0 | Assumption. |
| Utilisation | 0.9 | Assumption. Gives an arrival rate of 1.8 shoppers per minute (Poisson arrivals). |
| Length of each run | 120 minutes | Assumption. |
| Warm-up | 30 minutes | Shoppers arriving before this are left out of the statistics. |
| Switching rule | move if the other line is at least 2 longer | Assumption. Described in the video description, not on screen. |
| Seed | 10000 | Stated in the video. |
| Runs | 10,000 per policy | Stated in the video. |

"You" are the first shopper to arrive after minute 60 of each run. The picture in the video is run 1 (the first of the 10,000), not chosen for effect.

## Assumptions and limits

The model leaves out cashiers who work at different speeds, the walk from a snake to a free till, people who give up and leave, express lanes and self-checkout. All the numbers above are assumed. This is a model of a queue, not a study of any real shop, and it is not advice.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest
uv run python sim01_checkout/run.py
uv run python -I sim01_checkout/tokens.py
```

`run.py` runs the 10,000 shifts per policy and a sensitivity sweep (1,000 runs per setting) and rewrites `results.json`. It took about 2.5 minutes on a busy shared computer ([REPRODUCE.md](../REPRODUCE.md)). `tokens.py` then adds the derived numbers and the run-1 picture, and prints them. With `--script PATH` it instead checks every number quoted in a narration script against `results.json`. Timing fields (`elapsed_s`) vary by machine; everything else is deterministic.

## Every number in the video

Times are approximate positions in the 57-second video. "Key" is the path in `results.json`. Percentages are stored as fractions (0.4159 is shown as 42%).

| Time | Said or shown | Value | Key in `results.json` | How derived |
|---|---|---|---|---|
| 0:00 | "14 people who arrived after you were served first" | 14 | `run1.shortest_overtook_you` | Count in run 1 of later arrivals who started service before "you", under `shortest`. |
| 0:07 | "5 tills", "seed 10000" | 5; 10000 | `params.tills`; `seed` | |
| 0:09 | "your basket: 11 s" | 11 | `run1.your_service_s` | Service time of "you" in run 1, in seconds. |
| 0:13 | "The basket ahead of you takes over 8 minutes" (on screen 8.6 min) | 8.63 | `run1.big_basket_min` | Service time of the shopper directly ahead of "you", in minutes. |
| 0:14 | "You wait 14 minutes" (on screen 14.0 min) | 13.96 | `run1.shortest_wait_min` | Wait of "you" in run 1 under `shortest`. |
| 0:19 | "10,000" runs ("mornings, same shop") | 10000 | `runs` | |
| 0:20 | "42% of shoppers watched someone who came later get served first" | 0.4159 | `policies.shortest.share_overtaken` | Share of counted shoppers for whom a later arrival started service first. |
| 0:20 | "of 1,622,043 simulated shoppers" | 1622043 | `policies.shortest.customers` | Same count under every policy. |
| 0:26 | "with switching: still 36%" | 0.3609 | `policies.jockey.share_overtaken` | |
| 0:32 | "One long snake: 0%" | 0.0 | `policies.shared.share_overtaken` | Zero by construction: first come, first served. |
| 0:38 | "Average wait 2.84 minutes" (one big queue) | 2.838 | `policies.shared.mean_wait_min` | Mean over all counted shoppers; shown to two decimals. |
| 0:41 | "Separate lines, with switching: 2.82" | 2.824 | `policies.jockey.mean_wait_min` | Shown to two decimals. |
| 0:45 and 0:47 | Closing card: 5 lines with switching 2.82 min, one big queue 2.84 min | 2.824; 2.838 | `policies.jockey.mean_wait_min`; `policies.shared.mean_wait_min` | |
| 0:51 | Closing card: 36% and 0% watched a later arrival go first | 0.3609; 0.0 | `policies.jockey.share_overtaken`; `policies.shared.share_overtaken` | |

Numbers in the video description:

| Said | Value | Key in `results.json` | How derived |
|---|---|---|---|
| Separate lines, nobody switches, 3.44 minutes average | 3.442 | `policies.shortest.mean_wait_min` | |
| Switch when another line is at least 2 shorter | 2 | `derived.jockey_threshold` | Fixed rule in `tokens.py` and `model.py`. |
| Run 1: 11 seconds of shopping, 14.0 minutes wait, 8.6-minute basket, 14 later arrivals first | 11; 13.96; 8.63; 14 | `run1.your_service_s`; `run1.shortest_wait_min`; `run1.big_basket_min`; `run1.shortest_overtook_you` | As above. |

Not traced to a key: the small counts of people in each line shown at about 0:09 ("people in each line": 4, 3, 5) are a drawing of the picture run's start. They are not in `results.json`. The playback of the run itself is an animation, not a statistic.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
