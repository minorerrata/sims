# Second dates: why was every jerk you saw twice good-looking?

**Video:** "Every jerk you dated twice was good-looking" (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. All pictures are drawn in code from the simulation; no image is AI-generated. The video itself is not part of this repository.

**Watch:** <https://www.youtube.com/shorts/i3Rpmg_c6qc>

The channel: https://www.youtube.com/@tenthousandtuesdays

## The question

If looks and kindness have nothing to do with each other, can your own dating history still tell you that good-looking people are jerks?

## The model

One town of 10,000 single people. Each gets a looks score and a kindness score, dealt independently. You go on a first date with everybody and see someone again if looks + kindness + your mood that night is above your bar. Either quality can make up for the other; that trade-off is the whole effect.

| Parameter | Value | Note |
|---|---|---|
| People | 10,000 | Stated in the video. One town, not 10,000 runs. |
| Looks, kindness | independent, standard normal | Assumption. |
| "Good-looking" | looks above the town's median | Definition. |
| "Jerk" | kindness in the town's bottom fifth | Definition. |
| Mood | normal, standard deviation 0.5 | Assumption. |
| Your bar | set so that you see half of them again | Assumption, stated in the video. |
| Seed | 10000 | |

The effect is known as Berkson's paradox: J. Berkson, "Limitations of the Application of Fourfold Table Analysis to Hospital Data", *Biometrics Bulletin* 2(3), 1946, <https://doi.org/10.2307/3002000>. Jordan Ellenberg gives a dating version in *How Not to Be Wrong* (2014).

## Assumptions and limits

No real people and no survey data. The model does not say whether looks and kindness go together in real life; it shows that your dating history can't tell you. "All of them" and "none" are this town's numbers: in 200 other towns (seeds 10001 to 10200), 98 to 100% of the jerks seen again were good-looking, and 0 to 6 plain jerks got a second date. The effect fades or goes away if you insist on looks and kindness both, choose on only one of them, choose at random, or can't tell on a first date who is kind; `VARIANTS` in `model.py` runs these cases. That you are on other people's lists assumes that they choose the way you do.

## How to reproduce

From the repository root (about 2 seconds; rewrites `results.json`):

```
uv sync
uv run pytest sim10_second_dates
uv run python sim10_second_dates/model.py
```

## Every number in the video

| Said or shown | Value | Key in `results.json` |
|---|---|---|
| "ten thousand single people" | 10000 | `n` |
| "Half of them, you saw again" | 5000 | `main.seen_again` |
| "two hundred and sixty-six jerks" | 266 | `main.jerks_seen_again` |
| "Every one of them good-looking" | 266; 100% | `main.jerks_seen_again_goodlooking`; `main.share_of_your_jerks_goodlooking` |
| "Except in this town, we know they're not" | 20.3% of the good-looking and 19.7% of the plain are jerks | `main.town_jerk_rate_goodlooking`; `main.town_jerk_rate_plain` |
| "Most of the good-looking jerks" never called back | 750 of 1016 | `main.goodlooking_jerks_in_town` minus `main.jerks_seen_again_goodlooking` |
| "nearly a thousand plain ones" | 984 | `main.plain_jerks_in_town` |
| "Second dates: none" | 0 | `main.jerks_seen_again_plain` |

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
