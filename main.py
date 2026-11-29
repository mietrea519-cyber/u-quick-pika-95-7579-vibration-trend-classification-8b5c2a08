"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input), each a JSON line
{"timestamps": [...], "values": [...]}, and writes the matching .out file
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR (default /output).

Method (pure stdlib, fully deterministic):
  1. Split off low "floor" readings logged during inactive periods: the
     LARGEST gap in sorted log10 values. It is a step, not a floor, only
     when the low cluster is entirely before the high one, both sides have
     enough readings to confirm a change, and the jump is under 1 dex
     (a floor jump, sensor off, is typically much larger).
  2. Drop isolated glitches from shape analysis (they still count as active
     readings for the insufficient-data rules).
  3. Apply insufficient-data rules A (fewer than 15 active readings) and B
     (active span under 14 days).
  4. A departure is a run of rolling medians (window 5) above the early
     baseline + max(3*sigma, 0.05 dex) lasting at least 6 windows.
     Candidates are tried in time order and must meet the confirmed-change
     requirements (at least 6 readings before onset spanning 10 days; at
     least 7 at/after onset spanning 14 days).
  5. A tail-only departure of 2-5 elevated readings is rule C
     (insufficient_data). Otherwise no_change.
  6. A confirmed change is labelled by its post-onset shape: a return at
     least 65% of the way back toward the baseline is spike_recovery; a
     still-rising end is sustained_rise; a stable plateau is step_stable.
     Onset is the mid-level crossing: the first time the smoothed series
     crosses the pre-change baseline + min(0.12 dex, 60% of the total
     departure), which sits at the transition for steps and a few days
     into a gradual rise.
"""

import json
import math
import os
import sys


LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LOG_GAP = 0.12          # min log10 gap that can separate floor readings
MIN_ACTIVE = 15         # rule A
MIN_SPAN_DAYS = 14.0    # rule B
MIN_PRE_ONSET = 6       # readings strictly before onset, spanning >= 10 days
MIN_PRE_SPAN = 10.0
MIN_POST_ONSET = 7      # readings at/after onset, spanning >= 14 days
MIN_POST_SPAN = 14.0
MIN_RUN = 6             # rolling-median windows a departure must last
RECOVERY_FRAC = 0.65    # fraction of the way back that counts as recovered
RISE_LOG = 0.10         # log10 rise of the end over the post-onset start
ONSET_CAP = 0.12        # max log10 above baseline for the onset crossing
STEP_JUMP_MAX = 1.0     # dex: a larger jump is a floor, not a step


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return median([abs(x - med) for x in xs])


def logv(v):
    return math.log10(v) if v > 0 else -6.0


def theil_sen(xs, ys):
    """Robust line fit (median pairwise slope, median intercept)."""
    n = len(xs)
    if n < 2:
        return (median(ys) if ys else 0.0), 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx != 0:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return median(ys), 0.0
    b = median(slopes)
    a = median([y - b * x for x, y in zip(xs, ys)])
    return a, b


def binned_line(ts, ys, max_bins=8):
    """Fit a line to (time, value) binned by index into at most max_bins
    bins, each bin contributing its median time and median value."""
    n = len(ts)
    if n == 0:
        return 0.0, 0.0
    nb = min(max_bins, n)
    bx, by = [], []
    for k in range(nb):
        lo = k * n // nb
        hi = (k + 1) * n // nb
        if hi > lo:
            bx.append(median(ts[lo:hi]))
            by.append(median(ys[lo:hi]))
    return theil_sen(bx, by)


def split_floor(ts, vs):
    """Return (active_idx, floor_idx). The floor is the low cluster below
    the LARGEST log gap; a low cluster that steps up is a baseline, not
    a floor, and is kept."""
    n = len(vs)
    logs = [logv(v) for v in vs]
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    best_i, best_gap = None, 0.0
    for i in range(n - 1):
        gap = sl[i + 1] - sl[i]
        if gap >= LOG_GAP and gap > best_gap:
            best_i, best_gap = i, gap
    if best_i is None:
        return list(range(n)), []
    low = set(order[:best_i + 1])
    high = set(order[best_i + 1:])
    t_low = [ts[j] for j in low]
    t_high = [ts[j] for j in high]
    if max(t_low) < min(t_high):
        # Low cluster entirely before the high one: a step's baseline
        # when both sides can confirm a change and the jump is modest.
        jump = median([logs[j] for j in high]) - median([logs[j] for j in low])
        if len(low) >= MIN_PRE_ONSET and len(high) >= MIN_POST_ONSET \
                and (max(t_low) - min(t_low)) >= MIN_PRE_SPAN \
                and (max(t_high) - min(t_high)) >= MIN_POST_SPAN \
                and jump < STEP_JUMP_MAX:
            return list(range(n)), []
    active = [j for j in range(n) if j not in low]
    floor = [j for j in range(n) if j in low]
    return active, floor


def drop_glitches(idxs, ts, vs):
    """Remove isolated single-reading spikes/dips (log space). A reading is
    a glitch when it deviates far from both neighbours while the
    neighbours agree with each other."""
    if len(idxs) < 3:
        return list(idxs)
    logs = {j: logv(vs[j]) for j in idxs}
    keep = []
    for k, j in enumerate(idxs):
        if 0 < k < len(idxs) - 1:
            a, b = idxs[k - 1], idxs[k + 1]
            dev = logs[j] - 0.5 * (logs[a] + logs[b])
            spread = abs(logs[a] - logs[b])
            if abs(dev) > 0.5 and spread < 0.3:
                continue
        keep.append(j)
    return keep


def rolling_median(vals, win=5):
    """Centered rolling median."""
    out = []
    half = win // 2
    for k in range(len(vals)):
        lo = max(0, k - half)
        hi = min(len(vals), k + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def runs_above(rm, thresh, min_len):
    """Maximal runs of rm > thresh with length >= min_len, as (start,
    end) index pairs, end exclusive."""
    runs = []
    i = 0
    while i < len(rm):
        if rm[i] > thresh:
            j = i
            while j < len(rm) and rm[j] > thresh:
                j += 1
            if j - i >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def classify(ts, vs):
    n = len(ts)
    active, _floor = split_floor(ts, vs)
    if len(active) < MIN_ACTIVE:
        return "insufficient_data", None
    at = [ts[j] for j in active]
    if at[-1] - at[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    clean = drop_glitches(active, ts, vs)
    ct = [ts[j] for j in clean]
    if len(clean) < MIN_ACTIVE or ct[-1] - ct[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    logs = [logv(vs[j]) for j in clean]
    rm = rolling_median(logs, 5)

    # Noise from the LEVEL wander of the early readings (not from adjacent
    # diffs: slow wander has small diffs but a large level spread).
    m = min(max(8, len(clean) // 7), 40)
    base_early = median(logs[:m])
    sig_level = max(1.4826 * mad(logs[:m], base_early), 0.01)
    sig_rm = sig_level / math.sqrt(5.0)
    thresh = max(3.0 * sig_rm, 0.05)

    cands = runs_above(rm, base_early + thresh, MIN_RUN)
    for (s, e) in cands:
        # A candidate is real when its departure is sustained (the run
        # reaches the end, or the level stays up after it) or when its
        # peak is large (a spike, which returns to baseline by design).
        # A short, shallow excursion that falls back is drift/noise.
        pre_idx = [k for k in range(s)
                   if ct[s] - ct[k] <= 15.0][-15:]
        base_pre = median([logs[k] for k in pre_idx]) \
            if pre_idx else base_early
        peak_run = max(rm[s:e])
        sustained = e >= len(rm) - 5 or (
            e + 10 <= len(rm)
            and median(rm[e:e + 10]) > base_pre + 2.0 * thresh)
        if not sustained and peak_run - base_pre <= 0.15:
            continue
        label, onset = try_candidate(ct, logs, rm, s, base_early, thresh,
                                     sig_rm)
        if label is not None:
            return label, onset

    # Rule C: a clear upward departure only at the very end, 2-5 elevated
    # active readings (glitches excluded), with the midpoint-to-end time
    # under 7 days. Not a restart transient (long gap before the tail)
    # or a return to an earlier high regime.
    for k in range(2, 6):
        if len(clean) <= k:
            continue
        tail = rm[-k:]
        if all(x > base_early + thresh for x in tail):
            first_el = ct[-k]
            last_pre = ct[-k - 1]
            mid = 0.5 * (last_pre + first_el)
            if ct[-1] - mid >= 7.0:
                continue
            if first_el - last_pre > 7.0:
                continue
            if any(x > base_early + thresh for x in rm[:-k - 1]):
                continue
            return "insufficient_data", None

    return "no_change", None


def try_candidate(ct, logs, rm, dep, base_early, thresh, sig_rm):
    """Try the departure starting at rm index dep. Returns (label, onset)
    or (None, None) when the confirmed-change requirements fail."""
    # Pre-change baseline: median of readings in the 15 days before dep.
    pre_idx = [k for k in range(dep)
               if ct[dep] - ct[k] <= 15.0][-15:]
    base_pre = median([logs[k] for k in pre_idx]) if pre_idx else base_early
    # Total departure and the onset crossing level.
    peak = max(rm[dep:])
    dep_total = peak - base_pre
    cross = base_pre + min(ONSET_CAP, 0.6 * dep_total)
    # First crossing of the onset level, searching a little before dep.
    e = None
    for k in range(max(0, dep - 10), len(rm)):
        if rm[k] > cross:
            e = k
            break
    if e is None:
        return None, None
    onset = 0.5 * (ct[e - 1] + ct[e]) if e > 0 else ct[e]
    pre = [k for k in range(len(ct)) if ct[k] < onset]
    post = [k for k in range(len(ct)) if ct[k] >= onset]
    pre_span = (ct[pre[-1]] - ct[pre[0]]) if len(pre) >= 2 else 0.0
    post_span = (ct[post[-1]] - ct[post[0]]) if len(post) >= 2 else 0.0
    if len(pre) < MIN_PRE_ONSET or pre_span < MIN_PRE_SPAN \
            or len(post) < MIN_POST_ONSET or post_span < MIN_POST_SPAN:
        return None, None
    # Shape: recovery test, then rise vs step.
    post_rm = rm[e:]
    end_level = median(post_rm[-max(1, len(post_rm) // 4):])
    if end_level < base_pre + RECOVERY_FRAC * dep_total:
        return "spike_recovery", onset
    third = max(1, len(post_rm) // 3)
    first_level = median(post_rm[:third])
    last_level = median(post_rm[-third:])
    if last_level > first_level + RISE_LOG:
        return "sustained_rise", refine_rise_onset(ct, logs, onset)
    # A step must be abrupt: the smoothed series must go from 25% to
    # 75% of the level change within 10 days. A slow drift that takes
    # the whole series to climb is not a step; reject this candidate.
    step_size = end_level - base_pre
    if step_size <= 0:
        return None, None
    t25 = t75 = None
    for k in range(max(0, dep - 10), len(rm)):
        if t25 is None and rm[k] > base_pre + 0.25 * step_size:
            t25 = ct[k]
        if rm[k] > base_pre + 0.75 * step_size:
            t75 = ct[k]
            break
    if t25 is None or t75 is None or t75 - t25 > 10.0:
        return None, None
    return "step_stable", onset


def fit_window(ct, logs, t0, t1):
    """Theil-Sen line fit (binned) on readings with t0 <= t < t1.
    Returns (intercept, slope) or None when too few readings."""
    xs = [ct[k] for k in range(len(ct)) if t0 <= ct[k] < t1]
    ys = [logs[k] for k in range(len(ct)) if t0 <= ct[k] < t1]
    if len(xs) < 5:
        return None
    return binned_line(xs, ys)


def refine_rise_onset(ct, logs, onset0):
    """For a gradual rise the mid-level crossing lags the true onset
    (the rise accelerates). Refine it with a two-segment change-point
    search: the onset is the reading time minimising the total squared
    error of a line fit before it and a line fit after it, over a
    local +/-15 day window (a short window keeps the post-line on the
    early, least curved part of the rise). The candidate grid and the
    fit inputs are capped so a 30,000-reading series stays fast."""
    import bisect
    half = 15.0
    lo = bisect.bisect_left(ct, onset0 - half)
    hi = bisect.bisect_right(ct, onset0) - 1
    if hi < lo:
        return onset0
    n_cand = min(30, hi - lo + 1)
    cand_idx = [lo + (i * (hi - lo)) // max(1, n_cand - 1)
                for i in range(n_cand)] if n_cand > 1 else [lo]
    best = None
    for k in cand_idx:
        t0 = ct[k]
        a = bisect.bisect_left(ct, t0 - half)
        b = bisect.bisect_left(ct, t0)
        c = bisect.bisect_left(ct, t0 + half)
        pre_idx = _subsample(range(a, b), 200)
        post_idx = _subsample(range(b, c), 200)
        if len(pre_idx) < 5 or len(post_idx) < 5:
            continue
        a1, b1 = binned_line([ct[j] for j in pre_idx],
                             [logs[j] for j in pre_idx])
        a2, b2 = binned_line([ct[j] for j in post_idx],
                             [logs[j] for j in post_idx])
        sse = sum((logs[j] - (a1 + b1 * ct[j])) ** 2 for j in pre_idx) \
            + sum((logs[j] - (a2 + b2 * ct[j])) ** 2 for j in post_idx)
        if best is None or sse < best[0]:
            best = (sse, t0)
    if best is None:
        return onset0
    return best[1]


def _subsample(idxs, cap):
    """Evenly-spaced subsample of an index range, at most cap entries."""
    idxs = list(idxs)
    if len(idxs) <= cap:
        return idxs
    step = len(idxs) / cap
    return [idxs[int(i * step)] for i in range(cap)]


def solve_case(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if label in CHANGES:
        if onset is None:
            onset = ts[0]
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    stems = []
    if len(argv) > 1:
        stems = [argv[1]]
    else:
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                stems.append(name[:-3])
    for stem in stems:
        with open(os.path.join(in_dir, stem + ".in"), "r",
                  encoding="utf-8") as f:
            data = json.load(f)
        ans = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
