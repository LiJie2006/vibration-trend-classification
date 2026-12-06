#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation" (program/v1, Python 3.13, standard library only).

Protocol (from the bounty kit's competition.yaml / RULES.txt):
  * main.py reads every UTF-8 JSON line from a .in file in MAKEFUN_INPUT_DIR
    (default /input) and writes a UTF-8 JSON line to the matching .out file
    in MAKEFUN_OUTPUT_DIR (default /output), using the same stem.
  * Input: {"timestamps": [...], "values": [...]} -- equal-length arrays of
    4..30000 elements; times are finite, strictly increasing elapsed days in
    [0, 3650]; values are finite positive amplitudes <= 1e6.
  * Output: {"label": <one of the five>, "onset_time": <number|null>} --
    exactly these two keys. onset_time is a finite number inside the input
    time range for a change, null otherwise.
  * One run per test case, 1.2 s wall cap; the entry is run twice and the two
    outputs must be byte-identical, so this program is fully deterministic
    (no randomness, no wall-clock, no dict-order dependence).

Labels (brief):
  * sustained_rise  -- baseline keeps rising through the end.
  * step_stable     -- baseline moves to a persistent higher plateau
                       (abruptly, across an inactive period, or along a
                       finite ramp); a brief overshoot is possible.
  * spike_recovery  -- a genuine multi-reading, multi-day elevation peaks
                       and then recovers fully or mostly toward the earlier
                       baseline.
  * no_change       -- baseline essentially unchanged, including negligible
                       drift; temporary effects alone do not count.
  * insufficient_data -- rules A / B / C of the brief (see below).

Method (all in log10 space, where multiplicative changes are additive):
  1. Split off low "floor" readings logged during inactive periods.  The
     floor level can drift, so it is found locally (a reading far below
     the medians of its neighbours on both sides) plus globally (runs
     far below the active level, and stragglers at the flagged floor
     level); a genuine step is a temporal split at similar density and
     is never caught by either test.
  2. Apply insufficient-data rules A (fewer than 15 active readings) and
     B (active span under 14 days) on the active set.  Glitches during
     active periods still count as active readings, as the brief requires.
  3. Flag isolated sensor glitches (a reading far from the medians on both
     neighbouring sides while those sides agree with each other) and drop
     them from level estimation only.
  4. Bin the de-glitched active series into robust medians and scan single
     changepoints (step and log-linear rise) and double changepoints
     (spike: up then down) by exact weighted least squares with prefix
     sums.  A change must beat a constant baseline on BIC and clear an
     absolute effect floor (0.06 dex, between the largest negligible drift
     seen in the dev examples, 0.04 dex, and the smallest true step,
     0.09 dex) and a noise-relative floor.
  5. Classify the winning shape: spike when the level returns most of the
     way to baseline and stays there; sustained rise when the level is
     still rising through the last part of the series; otherwise a step.
     Validate the confirmed-change requirements (enough readings and span
     on both sides of onset); unconfirmed late departures fall through to
     rule C.
  6. Rule C: a clear upward departure only at the very end with 2-5
     elevated active readings and the brief's < 7 day midpoint condition
     is insufficient_data.  A lone glitch, a decaying restart transient
     and a return to an earlier high regime do not trigger it.
  7. Onset is the midpoint of the two active readings bracketing the
     detected transition (walked back to where the series first departs
     the baseline).  The checker allows +-4 days around the true bracket,
     so the midpoint of the correct bracket always passes.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (all in log10 units unless noted) ---------------------------
MIN_GAP_DEX = 0.30        # smallest log-gap that can separate floor/active
MIN_EFFECT_DEX = 0.06     # smallest level shift that counts as a change
GLITCH_DEX = 0.30         # deviation from both neighbours that marks a glitch
RULE_A_MIN_ACTIVE = 15    # rule A: fewer active readings -> insufficient
RULE_B_MIN_SPAN = 14.0    # rule B: active span < 14 days -> insufficient
RULE_C_MAX_TAIL = 5       # rule C: 2..5 elevated tail readings
RULE_C_MIN_TAIL = 2
RULE_C_MAX_DAYS = 7.0     # rule C: midpoint-to-last-active < 7 days
GAP_BREAK_DAYS = 10.0     # time gap that breaks a bin
MIN_PRE_COUNT = 6         # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 8.0        #   (brief says 10; lenient for onset error)
MIN_POST_COUNT = 7        # confirmed change: readings at/after onset
MIN_POST_SPAN = 12.0      #   (brief says 14; lenient for onset error)


# --- small numeric helpers -------------------------------------------------

def median(xs):
    """Median of a non-empty sequence (statistics-free, deterministic)."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _prefix_sums(w, x, y):
    """Prefix sums of w, w*x, w*y, w*x*y, w*x*x, w*y*y (leading zero)."""
    n = len(w)
    pw = [0.0] * (n + 1)
    pwx = [0.0] * (n + 1)
    pwy = [0.0] * (n + 1)
    pwxy = [0.0] * (n + 1)
    pwxx = [0.0] * (n + 1)
    pwyy = [0.0] * (n + 1)
    for i in range(n):
        wi = w[i]
        xi = x[i]
        yi = y[i]
        pw[i + 1] = pw[i] + wi
        pwx[i + 1] = pwx[i] + wi * xi
        pwy[i + 1] = pwy[i] + wi * yi
        pwxy[i + 1] = pwxy[i] + wi * xi * yi
        pwxx[i + 1] = pwxx[i] + wi * xi * xi
        pwyy[i + 1] = pwyy[i] + wi * yi * yi
    return pw, pwx, pwy, pwxy, pwxx, pwyy


def _seg_sse(p, a, b):
    """Weighted SSE of the best constant fit on bins [a, b)."""
    pw, _, pwy, _, _, pwyy = p
    w = pw[b] - pw[a]
    if w <= 0:
        return 0.0
    sy = pwy[b] - pwy[a]
    syy = pwyy[b] - pwyy[a]
    sse = syy - sy * sy / w
    return sse if sse > 0.0 else 0.0


def _seg_line_sse(p, a, b):
    """Weighted SSE of the best straight-line fit on bins [a, b)."""
    pw, pwx, pwy, pwxy, pwxx, pwyy = p
    w = pw[b] - pw[a]
    if w <= 0:
        return 0.0
    sx = pwx[b] - pwx[a]
    sy = pwy[b] - pwy[a]
    sxx = pwxx[b] - pwxx[a]
    sxy = pwxy[b] - pwxy[a]
    syy = pwyy[b] - pwyy[a]
    den = w * sxx - sx * sx
    if den <= 1e-12:
        return _seg_sse(p, a, b)
    # Explained SS = Sy^2/w + (w*Sxy - Sx*Sy)^2 / (w*(w*Sxx - Sx^2)).
    sse = syy - sy * sy / w - (w * sxy - sx * sy) ** 2 / (w * den)
    return sse if sse > 0.0 else 0.0


def _seg_line_slope(p, a, b):
    """Slope of the weighted straight-line fit on bins [a, b)."""
    pw, pwx, pwy, pwxy, pwxx, _ = p
    w = pw[b] - pw[a]
    if w <= 0:
        return 0.0
    sx = pwx[b] - pwx[a]
    sy = pwy[b] - pwy[a]
    sxx = pwxx[b] - pwxx[a]
    sxy = pwxy[b] - pwxy[a]
    den = w * sxx - sx * sx
    if den <= 1e-12:
        return 0.0
    return (w * sxy - sx * sy) / den


def _seg_mean(p, a, b):
    pw, _, pwy, _, _, _ = p
    w = pw[b] - pw[a]
    if w <= 0:
        return 0.0
    return (pwy[b] - pwy[a]) / w


# --- stage 1: floor / active split ----------------------------------------

def floor_split(t, y):
    """Return a boolean list: True where the reading is an active reading.

    Floor readings are logged during inactive periods at a level far below
    the active baseline.  The floor level can drift over the series, so
    it is found in stages:

    * Local: a reading far below the medians of its neighbours on BOTH
      sides (a step edge or a steep ramp disagrees on one side, so it is
      never caught here).  This catches floor readings interleaved with
      active ones, however the floor level drifts.
    * Gap: on the readings still unflagged, the lowest large gap in the
      sorted log-values.  It is accepted as a floor split only when the
      upper group surrounds the lower group in time (readings on both
      sides of it: an inactive block inside the active period), or when
      the lower group is a much more sparsely sampled block at one end
      (an inactive period before the activity starts, or after it ends).
      A genuine step fails both: its lower group is a temporal prefix at
      similar sampling density, and a spike's lower group is the baseline
      surrounding the spike, not surrounded by it.
    * Stragglers sitting at the flagged floor level are floor too.
    """
    n = len(y)
    active = [True] * n
    if n < 4:
        return active
    floor = [False] * n
    for i in range(n):
        prev = y[max(0, i - 4):i]
        nxt = y[i + 1:i + 5]
        if prev and nxt:
            if (y[i] < median(prev) - MIN_GAP_DEX
                    and y[i] < median(nxt) - MIN_GAP_DEX):
                floor[i] = True
        elif prev:
            if y[i] < median(prev) - 0.50:
                floor[i] = True
        elif nxt:
            if y[i] < median(nxt) - 0.50:
                floor[i] = True
    # Stage 2: lowest large gap among the readings still unflagged.
    rest = [i for i in range(n) if not floor[i]]
    if len(rest) >= 7:
        order = sorted(rest, key=lambda i: y[i])
        sy = [y[i] for i in order]
        cands = []
        for k in range(len(order) - 1):
            gap = sy[k + 1] - sy[k]
            if gap >= MIN_GAP_DEX:
                cands.append((sy[k], gap, k))
        cands.sort()
        for _thr, gap, k in cands:
            low = order[: k + 1]
            high = order[k + 1:]
            if len(low) < 2 or len(high) < 5:
                continue
            lt = [t[i] for i in low]
            ht = [t[i] for i in high]
            llo, lhi = min(lt), max(lt)
            hlo, hhi = min(ht), max(ht)
            lspan = lhi - llo
            hspan = hhi - hlo
            if hspan <= 0:
                continue
            u_before = hlo < llo
            u_after = hhi > lhi
            if u_before and u_after:
                for i in low:
                    floor[i] = True
                break
            if u_before != u_after and lspan > 0:
                dens_low = len(low) / lspan
                dens_high = len(high) / hspan
                if gap >= 0.35 and dens_low * 3.5 <= dens_high:
                    for i in low:
                        floor[i] = True
                    break
    # Stage 3: stragglers sitting at the floor level.
    if sum(floor) >= 3:
        flevel = median([y[i] for i in range(n) if floor[i]])
        rest_y = [y[i] for i in range(n) if not floor[i]]
        if len(rest_y) >= 5:
            level = median(rest_y)
            for i in range(n):
                if (not floor[i] and abs(y[i] - flevel) <= 0.25
                        and y[i] < level - 0.35):
                    floor[i] = True
    return [not f for f in floor]


# --- stage 2: glitch flagging ----------------------------------------------

def flag_glitches(t, y, active):
    """Flag isolated sensor glitches among the active readings.

    A reading is a glitch when it deviates from the median of its (up to)
    four neighbours on BOTH sides by more than GLITCH_DEX, while those two
    side-medians agree with each other (so a step edge or a steep ramp,
    where the sides disagree, is never flagged).  Flags are only used to
    drop readings from level estimation; glitches still count as active
    readings for rules A and B, as the brief requires.
    """
    idx = [i for i, a in enumerate(active) if a]
    m = len(idx)
    glitch = [False] * len(y)
    if m < 5:
        return glitch
    ay = [y[i] for i in idx]
    for j in range(m):
        prev = ay[max(0, j - 4):j]
        nxt = ay[j + 1:j + 5]
        dev_prev = dev_next = None
        if prev:
            dev_prev = abs(ay[j] - median(prev))
        if nxt:
            dev_next = abs(ay[j] - median(nxt))
        if dev_prev is not None and dev_next is not None:
            if (dev_prev > GLITCH_DEX and dev_next > GLITCH_DEX
                    and abs(median(prev) - median(nxt)) <= GLITCH_DEX):
                glitch[idx[j]] = True
        elif dev_prev is not None:
            # First/last readings: one-sided, but only a lone excursion.
            if dev_prev > GLITCH_DEX:
                glitch[idx[j]] = True
        elif dev_next is not None:
            if dev_next > GLITCH_DEX:
                glitch[idx[j]] = True
    return glitch


# --- stage 3: binning -------------------------------------------------------

def bin_series(t, y, keep):
    """Robust time bins: consecutive kept readings, odd-sized chunks.

    Chunks break at time gaps over GAP_BREAK_DAYS so a bin never straddles
    a long inactive gap.  Returns (bin_time, bin_value, bin_weight).
    """
    idx = [i for i, k in enumerate(keep) if k]
    n = len(idx)
    if n == 0:
        return [], [], []
    # Odd chunk size keeps the bin median an actual reading.
    m = max(5, n // 120)
    if m % 2 == 0:
        m += 1
    bt, by, bw = [], [], []
    start = 0
    while start < n:
        end = min(start + m, n)
        # Do not let a chunk straddle a long gap: cut before it.
        for j in range(start + 1, end):
            if t[idx[j]] - t[idx[j - 1]] > GAP_BREAK_DAYS:
                end = j
                break
        chunk = idx[start:end]
        bt.append(median([t[i] for i in chunk]))
        by.append(median([y[i] for i in chunk]))
        bw.append(float(len(chunk)))
        start = end
    return bt, by, bw


def _noise_scale_raw(y, keep):
    """Robust short-scale (white) noise from successive differences.

    Consecutive readings are ~a day apart, so a slow cycle moves them
    little while white noise dominates the difference; the median
    absolute successive difference therefore estimates the sensor noise
    without the cycle or the trend inflating it.
    """
    idx = [i for i, k in enumerate(keep) if k]
    vals = [y[i] for i in idx]
    if len(vals) < 3:
        return 0.01
    diffs = [abs(vals[j + 1] - vals[j]) for j in range(len(vals) - 1)]
    return max(1.4826 * median(diffs) / math.sqrt(2.0), 0.01)


def _noise_scale(by):
    """Fallback bin-noise scale from successive bin differences."""
    if len(by) < 3:
        return 0.01
    diffs = [abs(by[i + 1] - by[i]) for i in range(len(by) - 1)]
    s = 1.4826 * median(diffs) / math.sqrt(2.0)
    return max(s, 0.01)


# --- stage 4: changepoint scan ---------------------------------------------

def scan_models(bt, by, bw):
    """Scan step / rise / spike models on the binned series.

    Returns a dict with the best model per kind and the constant SSE:
    {"const_sse", "step": (sse, k, level0, level1) | None,
     "rise": (sse, k, level0, slope) | None,
     "spike": (sse, k1, k2, level0, level1) | None, "nbins", "noise"}.
    """
    b = len(by)
    out = {"const_sse": 0.0, "step": None, "rise": None, "spike": None,
           "nbins": b, "noise": _noise_scale(by)}
    if b < 4:
        return out
    p = _prefix_sums(bw, bt, by)
    const_sse = _seg_sse(p, 0, b)
    out["const_sse"] = const_sse
    if const_sse <= 0.0:
        return out
    # Single changepoint: step (constant/constant) and rise
    # (constant/linear).  Split k means bins [0, k) before, [k, b) after.
    best_step = None
    best_rise = None
    for k in range(2, b - 1):
        sse_step = _seg_sse(p, 0, k) + _seg_sse(p, k, b)
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, k, _seg_mean(p, 0, k),
                         _seg_mean(p, k, b))
        sse_rise = _seg_sse(p, 0, k) + _seg_line_sse(p, k, b)
        if best_rise is None or sse_rise < best_rise[0]:
            best_rise = (sse_rise, k, _seg_mean(p, 0, k),
                         _seg_line_slope(p, k, b))
    out["step"] = best_step
    out["rise"] = best_rise
    # Double changepoint: spike (level0 outside [k1, k2), level1 inside).
    best_spike = None
    for k1 in range(1, b - 2):
        for k2 in range(k1 + 2, b):
            # Outside = [0, k1) + [k2, b); inside = [k1, k2).
            w_out = (p[0][k1] - p[0][0]) + (p[0][b] - p[0][k2])
            if w_out <= 0:
                continue
            sy_out = (p[2][k1] - p[2][0]) + (p[2][b] - p[2][k2])
            syy_out = (p[5][k1] - p[5][0]) + (p[5][b] - p[5][k2])
            sse_out = syy_out - sy_out * sy_out / w_out
            if sse_out < 0.0:
                sse_out = 0.0
            sse = sse_out + _seg_sse(p, k1, k2)
            if best_spike is None or sse < best_spike[0]:
                best_spike = (sse, k1, k2, sy_out / w_out,
                             _seg_mean(p, k1, k2))
    out["spike"] = best_spike
    return out


def _bic(n, sse, params):
    if sse <= 0.0 or n <= 0:
        return float("inf")
    return n * math.log(sse / n) + params * math.log(n)


# --- stage 5: onset refinement ----------------------------------------------

def refine_onset(t, y, keep, approx_time, base_level, noise):
    """Onset as the midpoint of the readings bracketing the first departure.

    Walks back from the detected transition on a 5-reading rolling median:
    the onset is where the smoothed series last sits at the baseline
    (within tol) before a sustained departure.  The walk-back matters for
    gradual rises and ramps, where a two-level split lands mid-rise.  Falls
    back to the best two-segment split midpoint when no clean walk-back
    exists.  The checker's +-4 day tolerance around the true bracket
    makes the midpoint of the right bracket safe.
    """
    idx = [i for i, k in enumerate(keep) if k]
    n = len(idx)
    if n < 2:
        return None
    vals = [y[i] for i in idx]
    tt = [t[i] for i in idx]
    sm = []
    for j in range(n):
        sm.append(median(vals[max(0, j - 2):min(n, j + 3)]))
    # Baseline reference: upper part of the pre-change scatter.  Cycles
    # push the baseline up temporarily, so the departure must clear the
    # cycle's usual high, not just the baseline median.
    before = [y[i] for i in idx if t[i] < approx_time]
    if len(before) >= 5:
        sbefore = sorted(before)
        base_hi = sbefore[int(0.75 * (len(sbefore) - 1))]
    else:
        base_hi = base_level
    thr = base_hi + 0.05

    def _run_start(j0):
        """First index of the sustained elevated run at/after j0."""
        j = j0
        while j < n:
            if sm[j] > thr:
                run = 0
                k = j
                while k < n and sm[k] > thr:
                    run += 1
                    k += 1
                if run >= 3:
                    return j
                j = k
            else:
                j += 1
        return None

    pos = next((j for j in range(n) if tt[j] >= approx_time), n - 1)
    start = _run_start(max(0, pos - 3))
    if start is not None and start > 0:
        # Walk back over any adjacent elevated values (a transient
        # touching the departure belongs to the same run).
        j = start
        while j > 0 and sm[j - 1] > thr:
            j -= 1
        if j > 0:
            return 0.5 * (tt[j - 1] + tt[j])
    # Fallback: best two-segment constant split near approx_time.
    pos = min(range(n), key=lambda j: abs(tt[j] - approx_time))
    lo = max(1, pos - 12)
    hi = min(n - 1, pos + 12)
    wlo = max(0, lo - 6)
    whi = min(n, hi + 6)
    seg = idx[wlo:whi]
    sy = [y[i] for i in seg]
    pre = [0.0]
    pre2 = [0.0]
    for v in sy:
        pre.append(pre[-1] + v)
        pre2.append(pre2[-1] + v * v)

    def sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = pre[b] - pre[a]
        s2 = pre2[b] - pre2[a]
        r = s2 - s * s / cnt
        return r if r > 0.0 else 0.0

    best = None
    for s in range(max(1, lo - wlo), min(len(seg) - 1, hi - wlo) + 1):
        total = sse(0, s) + sse(s, len(seg))
        if best is None or total < best[0]:
            best = (total, s)
    if best is None:
        return None
    s = best[1]
    return 0.5 * (t[seg[s - 1]] + t[seg[s]])


def refine_rise_onset(t, y, keep, approx_time, base_level):
    """Onset of a gradual rise by a constrained piecewise fit.

    Scans candidate onset times (kept reading times near approx_time)
    for the best fit of: constant base_level before tau, then a line
    through (tau, base_level) with positive slope after tau.  The
    constraint pins the line to the baseline at the onset, which is what
    makes tau identifiable for a slow rise, where a walk-back (which
    waits until the level clears the cycle) lands late.  Returns the
    midpoint of the readings bracketing the best tau.
    """
    idx = [i for i, k in enumerate(keep) if k]
    n = len(idx)
    if n < 8:
        return None
    tt = [t[i] for i in idx]
    d = [y[i] - base_level for i in idx]
    # Prefix sums: count, sum d, sum d^2, sum d*t, sum t, sum t^2.
    p0 = [0.0] * (n + 1)
    p1 = [0.0] * (n + 1)
    p2 = [0.0] * (n + 1)
    p3 = [0.0] * (n + 1)
    p4 = [0.0] * (n + 1)
    p5 = [0.0] * (n + 1)
    for j in range(n):
        p0[j + 1] = p0[j] + 1.0
        p1[j + 1] = p1[j] + d[j]
        p2[j + 1] = p2[j] + d[j] * d[j]
        p3[j + 1] = p3[j] + d[j] * tt[j]
        p4[j + 1] = p4[j] + tt[j]
        p5[j + 1] = p5[j] + tt[j] * tt[j]
    lo_t = approx_time - 25.0
    hi_t = approx_time + 25.0
    best = None
    for j in range(3, n - 3):
        tau = tt[j]
        if tau < lo_t or tau > hi_t:
            continue
        # Pre: constant base_level -> SSE = sum d^2 over [0, j).
        pre_sse = p2[j]
        # Post: line through (tau, base_level): s* = A/B.
        cnt = p0[n] - p0[j]
        if cnt < 4:
            continue
        a = (p3[n] - p3[j]) - tau * (p1[n] - p1[j])
        bq = (p5[n] - p5[j]) - 2.0 * tau * (p4[n] - p4[j]) + tau * tau * cnt
        if bq <= 1e-12:
            continue
        s = a / bq
        if s <= 0:
            continue
        post_sse = (p2[n] - p2[j]) - a * a / bq
        total = pre_sse + (post_sse if post_sse > 0.0 else 0.0)
        if best is None or total < best[0]:
            best = (total, j)
    if best is None:
        return None
    j = best[1]
    if j <= 0:
        return tt[0]
    return 0.5 * (tt[j - 1] + tt[j])


def _line_slope(points):
    """Least-squares slope of (t, y) points."""
    n = len(points)
    if n < 2:
        return 0.0
    mt = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    den = sum((p[0] - mt) ** 2 for p in points)
    if den <= 1e-12:
        return 0.0
    return sum((p[0] - mt) * (p[1] - my) for p in points) / den


def _direct_spike(t, y, keep, effect_floor, noise):
    """Pattern test for a brief elevation with recovery, on kept readings.

    The binned BIC scan is weak for brief spikes (they move few bins),
    so spikes get a dedicated test: a run of >= 4 elevated readings
    spanning >= 1.5 days, followed by a sustained return most of the way
    to the baseline with no re-elevation for at least 7 days.  A step or
    a rise has no recovery; a weekly cycle re-elevates within days; a
    restart transient is brief and follows a long inactive gap.
    Returns the refined onset, or None.
    """
    n = len(t)
    idx = [i for i, k in enumerate(keep) if k]
    if len(idx) < 12:
        return None
    # Baseline reference: the 25th percentile of kept readings.  The
    # median is wrong when a step puts half the readings on a higher
    # plateau (the post-step level then poses as the baseline, and a
    # late plateau looks like a spike that "recovers" to it).
    svals = sorted(y[i] for i in idx)
    base = svals[int(0.25 * (len(svals) - 1))]
    thr = base + effect_floor
    elev = [i for i in idx if y[i] > thr]
    if len(elev) < 4:
        return None
    # Runs of elevated readings: a run continues across sparse
    # sampling (spike readings can be days apart) and breaks when a
    # non-elevated kept reading intervenes (a cycle trough, a
    # recovery) or when the time gap exceeds 7 days.  A plain time-gap
    # split is wrong: a weekly cycle's crests are separated by trough
    # readings, which is what actually breaks a run.
    elev_set = set(elev)
    runs = []
    run = []
    run_peak = None
    for i in idx:
        if i in elev_set:
            if run and t[i] - t[run[-1]] > 7.0:
                runs.append(run)
                run = []
                run_peak = None
            if run and y[i] < base + 0.5 * (run_peak - base):
                # The level has fallen more than halfway back toward
                # the baseline: the elevation ended (a spike that
                # recovers only mostly leaves its residual readings
                # above the threshold, and they must not extend the
                # run, or the run never ends and the recovery test
                # fails).
                runs.append(run)
                run = []
                run_peak = None
            run.append(i)
            run_peak = y[i] if run_peak is None else max(run_peak, y[i])
        elif run:
            runs.append(run)
            run = []
            run_peak = None
    if run:
        runs.append(run)
    for run in runs:
        if len(run) < 3:
            continue
        span = t[run[-1]] - t[run[0]]
        if span < 1.5:
            continue
        peak = max(y[i] for i in run)
        if peak - base < max(effect_floor, 0.10):
            continue
        # The run's median elevation must be substantial too: a cycle
        # crest or a noise cluster can put one reading high, but a
        # genuine spike holds most of its readings well above baseline.
        run_med = median([y[i] for i in run])
        if run_med - base < max(0.10, 2.0 * noise):
            continue
        # Recovery after the run: sustained, most of the way back.
        after = [i for i in idx if t[i] > t[run[-1]]]
        if len(after) < 5 or t[after[-1]] - t[after[0]] < 5.0:
            continue
        rec = median([y[i] for i in after])
        if (peak - rec) / (peak - base) < 0.5:
            continue
        # No re-elevation for at least 7 days after the run ends.  A
        # reading counts as re-elevation only if it rises more than
        # halfway back to the peak: a spike that recovers only mostly
        # leaves a residual elevation above base + effect_floor, and
        # that residual must not count as a new elevation (a weekly
        # cycle's crest does reach near the peak, so it still fails).
        # One stray noisy reading is not a re-elevation: require at
        # least two readings above the line (or one very high one).
        re_thr = base + 0.5 * (peak - base)
        re_high = [i for i in after
                   if t[i] <= t[run[-1]] + 7.0 and y[i] > re_thr]
        re_very = [i for i in re_high
                   if y[i] > base + 0.8 * (peak - base)]
        if len(re_high) >= 2 or re_very:
            continue
        # Not a restart transient: a short elevation right after a long
        # inactive gap.  (The checker's onset guarantee means a genuine
        # spike has active readings just before its onset, so a
        # >= 7-day kept-reading gap before a short run marks a restart
        # transient, not a spike.)
        prev = [i for i in idx if t[i] < t[run[0]]]
        gap_before = t[run[0]] - t[prev[-1]] if prev else 0.0
        if span < 5.0 and gap_before >= 7.0:
            continue
        # Onset by walk-back from the run start.
        onset = refine_onset(t, y, keep, t[run[0]], base, noise)
        if onset is not None:
            return onset
    return None


def _base_before(t, y, keep, approx_time):
    """Robust baseline: median of kept readings before approx_time."""
    before = [y[i] for i in range(len(t)) if keep[i] and t[i] < approx_time]
    if len(before) >= 5:
        return median(before)
    kept = [y[i] for i in range(len(t)) if keep[i]]
    if kept:
        return median(kept[: max(5, len(kept) // 4)])
    return 0.0


# --- main classification ----------------------------------------------------

def classify(t, v):
    """Return (label, onset_time|None) for one series."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(val) for val in v]

    # Stage 1: floor / active split.
    active = floor_split(t, y)
    aidx = [i for i, a in enumerate(active) if a]
    n_active = len(aidx)
    # Rules A and B (glitches count as active; floor readings do not).
    if n_active < RULE_A_MIN_ACTIVE:
        return "insufficient_data", None
    span_active = t[aidx[-1]] - t[aidx[0]]
    if span_active < RULE_B_MIN_SPAN:
        return "insufficient_data", None

    # Stage 2: glitches (level estimation only).
    glitch = flag_glitches(t, y, active)
    keep = [active[i] and not glitch[i] for i in range(n)]
    if sum(keep) < 8:
        keep = list(active)
    noise = _noise_scale_raw(y, keep)
    effect_floor = max(MIN_EFFECT_DEX, 1.0 * noise)

    # Stage 3a: dedicated spike pattern test (the binned BIC scan is
    # weak for brief spikes).  Confirmation as for any change.
    spike_onset = _direct_spike(t, y, keep, effect_floor, noise)
    if spike_onset is not None:
        spike_onset = min(max(spike_onset, t[0]), t[-1])
        if _confirmed(t, aidx, spike_onset):
            return "spike_recovery", round(spike_onset, 4)

    # Stage 3+4: binned changepoint scan.
    bt, by, bw = bin_series(t, y, keep)
    scan = scan_models(bt, by, bw)
    b = scan["nbins"]
    if b < 4 or scan["const_sse"] <= 0.0:
        return "no_change", None
    bic0 = _bic(b, scan["const_sse"], 1)

    # Candidate change models that clear BIC and the effect floors.
    cands = []  # (bic, kind, info)
    if scan["step"] is not None:
        sse, k, l0, l1 = scan["step"]
        if l1 - l0 >= effect_floor:
            cands.append((_bic(b, sse, 3), "step", scan["step"]))
    if scan["rise"] is not None:
        sse, k, l0, slope = scan["rise"]
        # Total rise by the end of the series (log-linear fit).
        end_level = l0 + slope * (bt[-1] - bt[k])
        if slope > 0 and end_level - l0 >= effect_floor:
            cands.append((_bic(b, sse, 4), "rise", scan["rise"]))
    if scan["spike"] is not None:
        sse, k1, k2, l0, l1 = scan["spike"]
        if l1 - l0 >= effect_floor:
            cands.append((_bic(b, sse, 4), "spike", scan["spike"]))
    cands = [c for c in cands if c[0] < bic0 - 5.0]
    cands.sort(key=lambda c: c[0])
    p = _prefix_sums(bw, bt, by)
    saw_unconfirmed = False

    for _, kind, info in cands:
        # Onset (bin boundary -> refined bracket midpoint).
        if kind == "step":
            _, k, l0, l1 = info
            approx = bt[k]
        elif kind == "rise":
            _, k, l0, slope = info
            approx = bt[k]
        else:  # spike
            _, k1, k2, l0, l1 = info
            approx = bt[k1]
        if kind == "rise":
            _, _, l0, _slope = info
            # A rise candidate whose total rise is tiny (end level barely
            # above the baseline) is really a step: the constrained
            # line fit then puts tau far too early (a step looks like a
            # slow line if the line starts early enough), so the
            # walk-back — the right estimator for a step edge — is the
            # onset, not tau.
            pre_vals = sorted(y[i] for i in range(n)
                              if keep[i] and t[i] < approx)
            base_hi = (pre_vals[int(0.75 * (len(pre_vals) - 1))]
                       if len(pre_vals) >= 5 else l0)
            wb = refine_onset(t, y, keep, approx,
                              _base_before(t, y, keep, approx), noise)
            total_rise = _slope * (bt[-1] - approx)
            if total_rise < 0.12:
                onset = wb
                if onset is None:
                    onset = refine_rise_onset(t, y, keep, approx, base_hi)
                if onset is None:
                    continue
            else:
                tau = refine_rise_onset(t, y, keep, approx, base_hi)
                if tau is None:
                    onset = wb
                elif wb is None:
                    onset = tau
                elif abs(wb - tau) >= 8.0:
                    onset = tau
                else:
                    onset = 0.5 * (wb + tau)
                if onset is None:
                    continue
        else:
            onset = refine_onset(t, y, keep, approx,
                                 _base_before(t, y, keep, approx), noise)
        if onset is None:
            continue
        onset = min(max(onset, t[0]), t[-1])

        # Confirmed-change requirements on ACTIVE readings (glitches count).
        if not _confirmed(t, aidx, onset):
            saw_unconfirmed = True
            continue

        if kind == "spike":
            _, k1, k2, l0, l1 = info
            # Recovery: level after the elevated segment, vs baseline
            # and peak.
            rec_level = _seg_mean(p, k2, b) if k2 < b else l0
            peak = l1
            recovered_frac = ((peak - rec_level) / (peak - l0)
                              if peak > l0 else 0.0)
            elev_days = bt[min(k2 - 1, b - 1)] - bt[k1]
            elev_bins = k2 - k1
            rec_bins = b - k2
            # Elevated readings (not just bins: a short spike can sit
            # inside a single bin) and whether the elevation follows a
            # long inactive gap (that would be a restart transient).
            elev_readings = sum(
                1 for i in range(n)
                if keep[i] and bt[k1] <= t[i] < bt[min(k2, b - 1)])
            first_elev = next((i for i in range(n)
                               if keep[i] and t[i] >= onset), None)
            prev_kept = [i for i in range(n)
                         if keep[i] and t[i] < onset]
            gap_before = (t[first_elev] - t[prev_kept[-1]]
                          if first_elev is not None and prev_kept else 0.0)
            transient_like = elev_days < 3.0 and gap_before >= 7.0
            if (recovered_frac >= 0.5 and elev_bins >= 1 and rec_bins >= 2
                    and elev_days >= 1.5 and elev_readings >= 3
                    and not transient_like):
                return "spike_recovery", round(onset, 4)
            # Not a convincing spike: skip this candidate (do not
            # relabel it as a step at the spike's location — a cycle
            # crest can win the spike BIC and is not a step).
            continue

        if kind == "step":
            _, k, l0, l1 = info
            # A persistent step's post-onset level must be stable: the
            # second half of the post segment must not fall back toward
            # the baseline (that would be a cycle or a spike, not a
            # plateau) and must stay clearly above it.
            mid = k + (b - k) // 2
            if mid < b:
                second = _seg_mean(p, mid, b)
                if second - l0 < MIN_EFFECT_DEX:
                    continue
                first = _seg_mean(p, k, mid)
                if first - second > 0.15:
                    continue

        # Step vs sustained rise: is the level still rising through the
        # post-onset series?  Compare medians of an early post-onset
        # window (25-45% of the post span, clear of any ramp) against a
        # late window (80-100%): a step (finite ramp included) is flat
        # there, a rise keeps climbing.  Medians average out the cycle;
        # a slope fit on the tail is too fragile when the cycle phase
        # biases it.  Fall back to the tail slope when the windows lack
        # readings.
        t_last = t[aidx[-1]]
        post_span = t_last - onset
        early = [y[i] for i in range(n)
                 if keep[i] and onset + 0.25 * post_span <= t[i]
                 <= onset + 0.45 * post_span]
        late = [y[i] for i in range(n)
                if keep[i] and t[i] >= onset + 0.8 * post_span]
        if len(early) >= 4 and len(late) >= 4:
            if (median(late) - median(early)
                    > max(0.08, 2.0 * noise)):
                return "sustained_rise", round(onset, 4)
            return "step_stable", round(onset, 4)
        seg = [(t[i], y[i]) for i in range(n)
               if keep[i] and t[i] >= onset + 0.6 * post_span]
        base_level = _base_before(t, y, keep, onset)
        end_level = (median([yy for _, yy in seg]) if seg else l0)
        if len(seg) >= 5 and seg[-1][0] - seg[0][0] >= 5.0:
            slope_tail = _line_slope(seg)
            rise_tail = slope_tail * (seg[-1][0] - seg[0][0])
            if (rise_tail > max(0.04, 1.0 * noise)
                    or rise_tail > 0.15 * (end_level - base_level)):
                return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)

    # No confirmed change: a detected-but-unconfirmed departure is
    # insufficient data (a late step that cannot be confirmed looks just
    # like rule B's floor-then-burst, and the brief excludes genuinely
    # ambiguous cases); otherwise rule C may apply to a late tail.
    if saw_unconfirmed:
        return "insufficient_data", None
    return _tail_or_no_change(t, y, active, glitch, keep)


def _confirmed(t, aidx, onset):
    """The brief's confirmed-change requirements on active readings."""
    pre = [i for i in aidx if t[i] < onset]
    post = [i for i in aidx if t[i] >= onset]
    pre_ok = (len(pre) >= MIN_PRE_COUNT
              and (t[pre[-1]] - t[pre[0]] >= MIN_PRE_SPAN
                   if len(pre) > 1 else False))
    post_ok = (len(post) >= MIN_POST_COUNT
               and (t[post[-1]] - t[post[0]] >= MIN_POST_SPAN
                    if len(post) > 1 else False))
    return pre_ok and post_ok


def _tail_or_no_change(t, y, active, glitch, keep):
    """Rule C check for a late-only departure, else no_change.

    Uses the raw active readings (glitches excluded from the elevated
    count only when isolated).  Returns ("insufficient_data", None) when
    rule C applies, else ("no_change", None).
    """
    n = len(t)
    aidx = [i for i, a in enumerate(active) if a]
    if len(aidx) < 3:
        return "no_change", None
    # Baseline: median of the de-glitched active readings over the first
    # 70% of the active span (a stable early level).
    kidx = [i for i, k in enumerate(keep) if k]
    if len(kidx) < 5:
        return "no_change", None
    t_end = t[aidx[-1]]
    t_start = t[aidx[0]]
    cut = t_start + 0.7 * (t_end - t_start)
    early = [y[i] for i in kidx if t[i] <= cut]
    if len(early) < 5:
        early = [y[i] for i in kidx[: max(5, len(kidx) // 2)]]
    base = median(early)
    # Last index that is not clearly elevated.
    last_normal = None
    for i in aidx:
        if y[i] <= base + 0.12:
            last_normal = i
    if last_normal is None:
        return "no_change", None
    tail = [i for i in aidx if t[i] > t[last_normal] and y[i] > base + 0.12]
    if not (RULE_C_MIN_TAIL <= len(tail) <= RULE_C_MAX_TAIL):
        return "no_change", None
    # All tail readings must be elevated (a lone glitch leaves a tail of
    # one, already excluded; a mixed tail is not a clear departure).
    if any(y[i] <= base + 0.12 for i in tail):
        return "no_change", None
    t_first_elev = t[tail[0]]
    mid = 0.5 * (t[last_normal] + t_first_elev)
    if t[aidx[-1]] - mid >= RULE_C_MAX_DAYS:
        return "no_change", None
    tail_level = median([y[i] for i in tail])
    # A restart transient does not trigger C: it follows an inactive gap
    # (no active readings, or floor readings, just before it) and is
    # modest.  A return to an earlier high regime is not a new departure.
    gap_before = t_first_elev - t[last_normal]
    if gap_before >= 5.0 and tail_level - base < 0.35:
        return "no_change", None
    # Earlier sustained high regime at the tail's level?
    if _earlier_high_level(t, y, keep, base, tail_level, t[last_normal]):
        return "no_change", None
    # A decaying tail (it falls back more than halfway toward the
    # baseline) is a transient, not a departure that rule C covers.
    if len(tail) >= 3 and (y[tail[-1]] - base
                           < 0.5 * (y[tail[0]] - base)):
        return "no_change", None
    return "insufficient_data", None


def _earlier_high_level(t, y, keep, base, tail_level, before_t):
    """True if the series already held the tail's level for >= 10 days."""
    idx = [i for i, k in enumerate(keep) if k and t[i] < before_t]
    if len(idx) < 5:
        return False
    # Sliding 10-day windows: any window whose median is near tail_level?
    j = 0
    while j < len(idx):
        w = [i for i in idx[j:] if t[i] - t[idx[j]] <= 10.0]
        if len(w) >= 5 and abs(median([y[i] for i in w]) - tail_level) <= 0.12:
            return True
        j += 1
    return False


# --- I/O --------------------------------------------------------------------

def process_case(data):
    try:
        ts = data["timestamps"]
        vs = data["values"]
        if len(ts) != len(vs) or len(ts) == 0:
            raise ValueError("bad input lengths")
        t = [float(x) for x in ts]
        v = [float(x) for x in vs]
        if any((not math.isfinite(x)) or x <= 0.0 for x in v):
            raise ValueError("bad values")
        if any((not math.isfinite(x)) for x in t):
            raise ValueError("bad times")
        label, onset = classify(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) >= 3:
        in_dir, out_dir = argv[1], argv[2]
    elif len(argv) == 2:
        in_dir = argv[1]
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        result = process_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
