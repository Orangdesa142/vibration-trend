# Vibration Trend Classifier

Classifies a vibration amplitude series into one of five trends:
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`, with the onset time of a confirmed change.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `*.in` JSON line in the input dir
(`{"timestamps": [...], "values": [...]}`) and writes the matching
`*.out` JSON line (`{"label": ..., "onset_time": ...}`).

## Method

Robust statistics only (stdlib, deterministic, ~0.1 s per case):

1. Remove the inactive "floor" readings via the largest log-gap below the
   median, with a temporal guard so a genuine step (a clean split: every
   low reading before every high reading) is never deleted as floor.
2. `insufficient_data` when fewer than 15 active readings remain, or they
   span under 14 days (rules A/B); or when a clear departure sits only at
   the very end with 2-5 elevated tail readings (rule C).
3. Baseline = median of the first 30 active readings; departure threshold
   = baseline + max(12% of baseline, 1.5 x IQR), which sits above the
   baseline's own cycle/noise yet below a real +20% step.
4. Rolling median (window 7) kills single glitches and brief restart
   transients; the first run above threshold lasting >= 4 readings and
   >= 1.5 days is the onset.
5. `spike_recovery` when the post-onset peak recovers more than half the
   way back to baseline by the end; otherwise `sustained_rise` when a
   least-squares slope over the post-onset readings (skipping the first
   quarter of the span) rises > 20% of the level, else `step_stable`.

## Score

Dev examples: 8/8 passed, 100/100 points (`grade-local --driver process`).
