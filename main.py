"""Vibration trend classifier.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...elapsed days...], "values": [...amplitudes...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output),
same stem:
  {"label": <one of the five labels>, "onset_time": <number|null>}

Method (all robust statistics, no model calls, deterministic):
  1. Drop the inactive "floor" readings: in log space the floor sits far
     below the active baseline, so the largest log-gap among values below
     the median separates floor from active when the gap is wide enough.
     A temporal guard keeps a genuine step from being deleted as floor:
     a step is a clean split (every low reading before every high
     reading), while a floor is interleaved or a middle block with active
     readings on both sides.
  2. Rules A/B (insufficient_data): fewer than 15 active readings, or the
     active readings span under 14 days.
  3. Baseline level B0 = median of the first 30 active readings; spread
     IQR = interquartile range of the same window. A departure threshold
     T = B0 + max(12% of B0, 1.5 * IQR) sits above the baseline's own
     cycle/noise (the IQR term) yet below a real +20% step.
  4. Smooth with a rolling median (window 7) to kill single glitches and
     short restart transients, then take the first run above T lasting at
     least 4 readings and 1.5 days as the onset candidate.
  5. Rule C (insufficient_data): if no run is found but the tail shows
     2-5 elevated readings whose midpoint-to-end is under 7 days.
  6. Classify the confirmed change: spike_recovery when the post-onset
     peak recovers more than half the way back to baseline by the end;
     otherwise sustained_rise when a least-squares slope over the
     post-onset readings (after skipping the first quarter of the span,
     so a step's ramp does not count) rises more than 20% of the level,
     else step_stable.
"""

import json
import math
import os
import statistics


def _median(xs):
    return statistics.median(xs)


def _pct(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def _active_indices(timestamps, values):
    """Indices of the active readings, with the inactive floor removed."""
    n = len(values)
    sv = sorted(values)
    med = sv[n // 2]
    lows = [x for x in sv if x < med and x > 0]
    if len(lows) < 4:
        return list(range(n))
    best_gap, best_a, best_b = 0.0, None, None
    for a, b in zip(lows, lows[1:]):
        g = math.log(b) - math.log(a)
        if g > best_gap:
            best_gap, best_a, best_b = g, a, b
    if best_gap > 0.35:
        thr = math.sqrt(best_a * best_b)
        lower = sum(1 for x in values if x < thr)
        if lower >= max(3, int(0.05 * n)):
            # Temporal guard: a genuine step is a clean split (every low
            # reading before every high reading). A floor is interleaved
            # or a middle block, so active readings exist on both sides.
            # Never delete a whole pre-step baseline as "floor".
            low_ts = [timestamps[i] for i in range(n) if values[i] < thr]
            high_ts = [timestamps[i] for i in range(n) if values[i] >= thr]
            if low_ts and high_ts and max(low_ts) < min(high_ts):
                return list(range(n))
            return [i for i in range(n) if values[i] >= thr]
    return list(range(n))


def _rolling_median(vals, w=7):
    n = len(vals)
    out = []
    h = w // 2
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append(_median(vals[lo:hi]))
    return out


def classify(timestamps, values):
    n = len(timestamps)
    act = _active_indices(timestamps, values)
    ta = [timestamps[i] for i in act]
    va = [values[i] for i in act]
    na = len(ta)
    # Rule A: too few active readings. Rule B: active span too short.
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None

    k = min(30, na)
    b0 = _median(va[:k])
    iqr = _pct(va[:k], 0.75) - _pct(va[:k], 0.25)
    thresh = b0 + max(0.12 * b0, 1.5 * iqr)
    s = _rolling_median(va, 7)

    runs = []
    i = 0
    while i < na:
        if s[i] > thresh:
            j = i
            while j + 1 < na and s[j + 1] > thresh:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    onset_idx = None
    for a, b in runs:
        if (b - a + 1) >= 4 and (ta[b] - ta[a]) >= 1.5:
            onset_idx = a
            break

    if onset_idx is None:
        # Rule C: a clear upward departure only at the very end, with
        # 2-5 elevated tail readings and midpoint-to-end under 7 days.
        tail_t = b0 + max(0.12 * b0, 1.0 * iqr)
        for j in range(max(0, na - 5), na):
            if va[j] > tail_t:
                cnt = sum(1 for x in va[j:] if x > tail_t)
                if 2 <= cnt <= 5:
                    mid = (ta[j - 1] + ta[j]) / 2 if j > 0 else ta[j]
                    if ta[-1] - mid < 7:
                        return "insufficient_data", None
                break
        return "no_change", None

    post_count = na - onset_idx
    post_span = ta[-1] - ta[onset_idx]
    if post_count < 7 or post_span < 14:
        return "insufficient_data", None

    end_level = _median(va[-7:])
    peak = max(va[onset_idx:])
    if peak > b0 * 1.4 and (peak - end_level) > 0.5 * (peak - b0):
        return "spike_recovery", ta[onset_idx]

    # Rise vs step: slope of the post-onset readings after skipping the
    # first quarter of the span (a step's ramp lives there).
    skip_t = ta[onset_idx] + 0.25 * post_span
    xs, ys = [], []
    for kk in range(onset_idx, na):
        if ta[kk] >= skip_t:
            xs.append(ta[kk])
            ys.append(va[kk])
    if len(xs) >= 5:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        slope = num / den if den else 0.0
        span_rem = xs[-1] - xs[0]
        level = _median(ys)
        if slope * span_rem > 0.2 * level:
            return "sustained_rise", ta[onset_idx]
    return "step_stable", ta[onset_idx]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            case = json.loads(f.read())
        label, onset = classify(case["timestamps"], case["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[: -len(".in")]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
