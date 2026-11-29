# Vibration Trend Classification

![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mietrea519-cyber/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)
![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mietrea519-cyber/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)

Entry for [Vibration Trend Classification](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) — a program that classifies a vibration time series and estimates when its trend changed.

## How it works

`main.py` (Python 3.13, standard library only) reads every `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching `.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`). Each input is a JSON line `{"timestamps": [...], "values": [...]}`; each output is `{"label": ..., "onset_time": ...}` with one of `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

The classifier works in log space, which turns multiplicative vibration changes into additive shifts:

1. **Floor split.** The lowest large gap in the sorted log values separates readings logged while the sensor was inactive. It is a step, not a floor, only when the low cluster is entirely before the high one, both sides have enough readings to confirm a change, and the jump is under 1 dex.
2. **Glitch removal.** Isolated single-reading spikes and dips are dropped from shape analysis (they still count as active readings for the insufficient-data rules).
3. **Insufficient-data rules.** Fewer than 15 active readings, or an active span under 14 days, means `insufficient_data`. A clear departure only in the last 2–5 readings is rule C (`insufficient_data`).
4. **Departure detection.** A run of rolling medians (window 5) above the early baseline by more than `max(3σ, 0.05 dex)` — σ from the level wander of the early readings — lasting at least 6 windows. A candidate is real when its departure is sustained to the end of the series (or the level stays up after it) or when its peak is large, as a spike is. A short, shallow excursion that falls back is drift or noise. Candidates must meet the confirmed-change requirements (at least 6 readings before onset spanning 10 days; at least 7 at/after onset spanning 14 days).
5. **Shape.** A return at least 65% of the way back toward the baseline is `spike_recovery`. A still-rising end is `sustained_rise`; a stable plateau is `step_stable`. A step must be abrupt — the smoothed series must go from 25% to 75% of the level change within 10 days — so a slow drift is `no_change`, not a step.
6. **Onset.** The mid-level crossing (the first time the smoothed series crosses the pre-change baseline plus `min(0.12 dex, 60% of the total departure)`) gives the transition for steps and spikes. For a gradual rise it lags, so the onset is refined with a two-segment change-point search: the reading time minimising the squared error of a line fit before it and a line fit after it over a local ±15 day window.

## Running it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

No dependencies beyond the Python 3.13 standard library. The program never deletes the output directory itself — it only writes `.out` files inside it — so it is safe on the grader's bind-mounted `/output`.

## Tests

Against the kit's 8 development cases with the real checker: **8/8 pass** (dev-1 sustained_rise onset 43.65 vs 42.09; dev-4 step_stable onset exactly 74.088; dev-6 step_stable 50.385 vs 50.99; dev-7 spike_recovery 38.71 vs 38.99; dev-2/5/8 no_change; dev-3 insufficient_data). Synthetic edge cases also pass: fewer than 15 readings and short spans are insufficient, tail-only departures are insufficient, a slow linear drift is no_change, and a 30,000-reading series solves in ~0.1 s (limit 1.2 s per case). Output is byte-identical across repeated runs.
