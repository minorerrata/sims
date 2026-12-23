# Parking: take the first gap, or check by the door first?

**Video:** "Take This Space, or Drive Closer? We Simulated 10,000 Car Parks" (Ten Thousand Tuesdays, a Short)

The narration is a synthetic voice. Every picture is drawn in code from the simulation; no image is AI-generated. The pigeon is not in the model. The video itself is not part of this repository.

**Watch:** not yet published (the link is added when the video is public).

## The question

You drive along a row of parked cars towards a door and reach the first gap. Take it and walk, or drive on in case there is something closer?

## The model

`model.py` (the rules), `run.py` (every case). One row of spaces; space 1 is next to the door and cars enter from the far end.

- Cars arrive at random (Poisson) and stay a random time (exponential), so about 80 are parked at once. Each of the 10,000 car parks starts empty and runs for ten average stays (a ten-hour day if people stay an hour). Then you arrive.
- Drivers cannot see past the parked cars. Three rules, as in Krapivsky and Redner (their names in brackets):
  - **First space seen** (meek): stop just behind the last parked car.
  - **First gap** (prudent): drive in past the last car and take the first gap, at its door end. If there is none, turn at the door and park behind the last car.
  - **Door first** (optimistic): drive to the door, turn round, take the nearest empty space on the way back.
- **Headline case:** everyone else takes the first gap. You try each rule on the same car park, so the comparison is paired. Other cases let 10, 25, 50, 75 or 100% of the others go door first, or change the size, the length of the day and the spread of the stays.
- **Trip time:** the drive from the entrance (120 spaces from the door), including the drive back if you turned, plus the walk to the door.
- **A closer space** is an empty space nearer the door than the one you took. That figure does not depend on any speed.

| Parameter | Value | Where it comes from |
|---|---|---|
| Space width | 2.5 m | Rounded from the 2.4 m of a UK council's street guidance [P3] |
| Driving speed | 10 km/h (also 5, 7.5, 15, 20) | Low-speed limits posted by two Australian councils: 10 and 20 km/h [P4] |
| Walking speed | 1.2 m/s (also 1.0, 1.4) | A published gait study: 1.11 to 1.21 m/s for ages 18 to 59 [P5] |
| Cars parked at once | about 80 (also 20, 40, 160) | **Assumption** |
| Entrance | 120 spaces from the door | **Assumption**; it adds the same to every rule |
| Who else is there | everyone else takes the first gap | **Assumption**; we found no count of which rule real drivers use |
| Seed, runs | 10000; 10,000 car parks a case (5,000 for the 160-car cases) | stated in the video |

## Assumptions and limits

This is a model for curiosity, not advice about any real car park. No real car park was measured. It leaves out aisles and one-way arrows, seeing gaps from a distance, two cars wanting the same space, queues behind a car that turns, rain and shopping. Turning round is free in the model; if it costs you more than about 53 s, taking the first gap is quicker.

The answer flips:

- **If the others do it too.** At 10 km/h, door first stops paying once about three in four other drivers also go door first. If everyone does, the average trip is 236 s, against 175 s if everyone takes the first gap.
- **If you drive hardly faster than you walk.** Door first wins only above about 1.13 times walking pace.
- **The 94% moves with size:** 80% with about 20 cars, 97% with about 160.

**Published work points the other way in other settings.** Krapivsky and Redner [P1, P2] favour the first gap, for car parks where every driver follows the same rule; our runs in which everyone follows one rule agree with them at 10 km/h. In a 1998 model of a seven-row car park [P6], taking the first space in a chosen row averaged 61 s, and hunting from row to row for the closest averaged 71 s.

## How to reproduce

From the repository root (see the root [README](../README.md) and [REPRODUCE.md](../REPRODUCE.md)):

```
uv sync
uv run pytest sim09_parking
uv run python -I sim09_parking/run.py
uv run python -I sim09_parking/tokens.py
```

`run.py` runs every case and rewrites `results.json` and `picture_run.json` (about 70 s with the default four processes, 150 s with one; `--processes N` changes the speed, not the results; `--out DIR` writes elsewhere). `tokens.py` is read-only: it computes every number below and fails if one differs from the one used in the video. The tests check the three rules on hand-worked rows, the trip times, the exact densities published in [P1] for a crowd that goes door first, and the numbers in the video.

## The car parks in the pictures

- **Car park 7,674**, the opening and the race. The rule, fixed in `run.py`: the lowest-numbered car park in which the space by the door is empty, exactly 80 cars are parked, your first gap is the median one or within one of it, and 75 to 95 cars have parked elsewhere since the space by the door fell empty (median 85). Its whole history is in `picture_run.json`. The first gap is space 54; spaces 1, 4, 6 and 8 to 20 are empty and closer.
- **Car park 589**, "if everyone does it". The rule, in `tokens.py`: the lowest-numbered car park with exactly 80 cars whose nearest empty space is the median one or within one of it, when everyone goes door first.

## Every number in the video and its description

Keys are paths into `results.json`; `H` is `cells.head` and `S` is `speeds.10kmh_1.2ms`. Shares are stored as fractions (0.9433 is shown as 94%).

| Said or shown | Value | Key | Note |
|---|---|---|---|
| "ten thousand car parks"; seed 10000 | 10000; 10000 | `H.runs`; `seed` | |
| "about 80 cars in each car park" | 79.9 | `H.parked` | |
| "Eighty-one drivers never checked"; the counter to 81 | 81 | `picture.cars_parked_elsewhere_since_space1_vacated` | Car park 7,674: 81 cars arrived while space 1 stood empty, none took it. |
| "94% of the time, you walk past a closer one" | 0.9433 | `H.closer_than_gap_empty` | |
| The marked stretch of the chart: 50 or more spaces closer | 0.5102 | `H.closer_by_at_least.50` | Half the time, by fifty spaces or more; drawn, with no number on it. |
| "That's you, at the door" `1:51`; "still walking" `2:52` | 111.0 s; 171.9 s | from `picture_run.json` | The trip times of the two rules in car park 7,674. |
| "On average, checking wins": `about 2 min`, `about 3 min` | 122.4 s; 175.0 s | `H.S.door_first`; `H.S.first_gap` | Shown as 122 s and 175 s in the description. |
| "the average driver gets there later": `about 4 min`, `about 3 min` | 235.7 s; 175.0 s | `worlds.80_10kmh_1.2ms` | Everyone door first (236 s), against everyone first gap. |
| It stops paying at about three in four (description) | 0.03 s | `cells.share75.S.door_saves` | What door first still saves you when 75% of the others do it too. |
| A turn that costs more than about 53 s cancels it (description) | 52.6 s | `H.S.door_saves` | |

## Sources

- **[P1]** P. L. Krapivsky and S. Redner, "Simple Parking Strategies", arXiv:1904.06612 (2019): the one-row model and the three rules.
- **[P2]** P. L. Krapivsky and S. Redner, arXiv:2003.10603 (2020): the follow-up, with any driving speed.
- **[P3]** Surrey County Council, healthy streets guidance, <https://surreycc.gov.uk/land-planning-and-development/healthy-streets/requirements-and-guidance/section?id=10.4>.
- **[P4]** Northern Beaches Council, <https://northernbeaches.nsw.gov.au/council/news/media-releases/safety-reminder-users-council-car-parks>; Mosman Council, <https://mosman.nsw.gov.au/news/council-news/hamlet-lane-shared-zone>.
- **[P5]** NIH Toolbox gait study, Table 1, <https://pmc.ncbi.nlm.nih.gov/articles/PMC6363908>.
- **[P6]** C. R. Cassady and J. E. Kobza, *Transportation Science* 32(1) (1998), read through its abstract and a university news report, <https://www.newsarchive.msstate.edu/newsroom/article/1998/04/researcher-advises-save-mall-time-park-and-walk>.

## Licence

Code: MIT, see [LICENSE](../LICENSE). Text and data files (this README, `results.json`, `picture_run.json`): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

A Minor Errata production.
