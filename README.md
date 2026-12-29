# Ten Thousand Tuesdays: simulation code

The code behind the **Ten Thousand Tuesdays** videos. Each video asks a small everyday question, builds a simple model of it in code, and runs it 10,000 times. Every simulated number shown on screen or written in a video description comes from one of the eight simulations here; outside figures are cited to their papers.

*A Minor Errata production.*

- **Seed: 10000.** Every simulation uses the seed 10,000, and the same run index draws the same random numbers under every policy (common random numbers), so the comparisons between policies are paired.
- Each simulation writes one `results.json`, the single source of every number. Re-running with the same seed and the pinned dependencies reproduces it; `REPRODUCE.md` records the results of doing so.
- These are models for curiosity, built on assumed numbers that each video states. They are not studies of any real shop, road, route, airline or flat market, and they are not advice.

## Contents

| Folder | Video | What it simulates |
|---|---|---|
| [`sim01_checkout/`](sim01_checkout/README.md) | Checkout queues (Short) | Five tills: separate lines, separate lines with switching, one snake queue |
| [`sim02_phantom_jam/`](sim02_phantom_jam/README.md) | Phantom jam (Short) | One-lane ring road, Nagel-Schreckenberg model, one driver brakes |
| [`sim03_plane_boarding/`](sim03_plane_boarding/README.md) | Plane boarding (Short) | 12 rows by 6 seats, one aisle; boarding orders compared |
| [`sim04_bus_bunching/`](sim04_bus_bunching/README.md) | Bus bunching (Short) | Loop route, 20 stops, 6 buses; leave alone, extra bus, holding rules |
| [`sim05_optimal_stopping/`](sim05_optimal_stopping/README.md) | The 37% rule (Short) | Flat hunting among 20 flats; the 37% rule against a lower-the-bar rule |
| [`sim06_escalator/`](sim06_escalator/README.md) | The escalator (Short) | One escalator, 500 people at once: stand right and walk left against everybody standing |
| [`sim09_parking/`](sim09_parking/README.md) | Parking (Short) | One row of about 80 parked cars: take the first gap, or drive to the door first |
| [`sim10_second_dates/`](sim10_second_dates/README.md) | Every jerk you dated twice (Short) | One town of 10,000 single people, looks and kindness unrelated: who gets a second date |

Folder numbers follow the order in which the simulations were built, so there are gaps.

Each linked folder README gives the video's question, the model and its assumptions, how to reproduce, and a table that traces every number in the video to a `results.json` key.

`sim10_second_dates` is one small town rather than 10,000 runs, so it has only `model.py`, `tests/` and `results.json`. Each of the other folders holds `model.py` (the model), `run.py` (the 10,000-run experiment), `tokens.py` (derived and picture-run numbers, and an optional check that each number quoted in a narration script matches `results.json`), `tests/`, and the committed outputs (`results.json`, plus `sens.json`, `sweep.json` and per-run `.npz` files where the simulation has them).

## Set-up

Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/). The dependencies are pinned in `pyproject.toml` (NumPy 2.3.5; pytest 8.4.2 for the tests).

```
uv sync
uv run pytest
```

Run every command from the repository root. `run.py` and `tokens.py` rewrite the `results.json` files in place (for sim06 and sim09, only `run.py` does; for sim10, `model.py`), so copy the repository first if you want to compare against the committed files. Timing fields in `results.json` (`elapsed_s`, `runtime_s`, `wall_s`) depend on the machine; everything else is deterministic.

## Reproducing each video

The commands use the defaults: 10,000 runs per case and 1,000 per sensitivity setting. Fewer runs give different numbers from the videos; only the defaults reproduce them. On a busy shared desktop, the 37% simulation took seconds, the checkout and jam simulations under 3 minutes each, bus bunching about 4 minutes and plane boarding about 11 minutes (`REPRODUCE.md` lists the times); a quiet machine is faster. After `run.py`, `tokens.py` adds the derived numbers and the picture run (run 1, or the run chosen by the rule the video states). With `--script PATH` it instead checks every `{{token}}` in a narration script against `results.json`.

| Video | Commands | Where the numbers are |
|---|---|---|
| Checkout queues | `uv run python sim01_checkout/run.py`<br>`uv run python -I sim01_checkout/tokens.py` | `sim01_checkout/results.json`: `policies`, `sweep`, `run1`, `derived` |
| Phantom jam | `uv run python sim02_phantom_jam/run.py`<br>`uv run python -I sim02_phantom_jam/tokens.py` | `sim02_phantom_jam/results.json`: `tap`, `notap`, `sparse`, `steady1`, `derived`, `pic`; `sweep.json` |
| Plane boarding (Short) | `uv run python sim03_plane_boarding/run.py`<br>`uv run python -I sim03_plane_boarding/tokens.py` | `sim03_plane_boarding/results.json`: `base`, `d12`, `nobags`, `swap10`, `long`, `rank`, `sensitivity`, `derived`; `sens.json` |
| Bus bunching | `uv run python sim04_bus_bunching/run.py`<br>`uv run python -I sim04_bus_bunching/tokens.py` | `sim04_bus_bunching/results.json`: `cases`, `paired`, `sensitivity`, `derived`, `pic`; `sens.json` |
| The 37% rule | `uv run python -I sim05_optimal_stopping/run.py`<br>`uv run python -I sim05_optimal_stopping/tokens.py` | `sim05_optimal_stopping/results.json`: `cases`, `paired`, `sensitivity`, `derived`, `pic`; `sens.json` |
| The escalator | `uv run python -I sim06_escalator/run.py`<br>`uv run python -I sim06_escalator/tokens.py`<br>`uv run python -I sim06_escalator/picture_run.py` | `sim06_escalator/results.json`: `headline`, `demand_sweep_rise24`, `rise_sweep_stream_w40`, `crossover`, `analytic`, `sensitivity_crowd500_rise24_w40`; `picture_run.json` |
| Parking | `uv run python -I sim09_parking/run.py`<br>`uv run python -I sim09_parking/tokens.py` | `sim09_parking/results.json`: `cells`, `worlds`, `picture`; `picture_run.json` |
| Every jerk you dated twice | `uv run python sim10_second_dates/model.py` | `sim10_second_dates/results.json`: `main`, `main_200_towns`, `variants` |

Except for the escalator, parking and second dates, `run.py` also takes `--runs N`, `--sens-runs N` (`--sweep-runs N` for the checkout and jam simulations) for quick trial runs, and `--stage` to run one stage of the larger simulations (for example `--stage main`).

## Licence

- **Code:** MIT, see `LICENSE`.
- **Text and data files** (this README, `REPRODUCE.md`, and the `results.json`, `sens.json`, `sweep.json` and `.npz` output files): CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.

The videos themselves, with their narration, artwork and music, are separate works and are not part of this repository.

A Minor Errata production.
