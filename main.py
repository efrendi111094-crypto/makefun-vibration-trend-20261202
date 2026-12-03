"""Vibration trend classification and onset estimation.

Reads one case (a JSON line with "timestamps" and "values") from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log space, because changes are multiplicative):
  1. Remove inactive "floor" readings: a global log-gap split, then a local
     dip test against neighbouring readings.
  2. Remove isolated sensor glitches (single readings far from both sides).
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, means insufficient_data.
  4. Baseline from the first readings (guaranteed pre-onset), noise scale
     from residuals around a rolling median.
  5. Spike check on the smoothed series: a sustained multi-day elevation
     that later falls back toward the baseline.
  6. Changepoint scan (prefix sums, O(n)): constant-vs-constant for a step,
     constant-vs-linear for a sustained rise. A change needs a real
     magnitude (not just statistical significance, so slow drift stays
     no_change) and must satisfy the confirmation counts/spans.
  7. Rule C: a departure confined to the very tail, with only 2-5
     elevated readings and under 7 days from its midpoint to the end,
     is insufficient_data. Brief restart transients are no_change.

Deterministic, standard library only, no network, no randomness.
"""

import json
import math
import os
import sys

LOG2 = math.log(2.0)


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def quantile(xs, q):
    """Linear-interpolated quantile of a non-empty list."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def rolling_median(xs, win=9):
    n = len(xs)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # Log values (values are positive amplitudes per the brief).
    xs = [math.log(v) if v > 0 else math.log(1e-12) for v in vs]

    # ---------- 1. floor removal ----------
    active = [True] * n
    order = sorted(range(n), key=lambda i: xs[i])
    sx = [xs[i] for i in order]
    best_gap = 0.0
    best_k = -1
    for k in range(1, n):
        if k < 2 or n - k < 4:
            continue
        gap = sx[k] - sx[k - 1]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    if best_k > 0 and best_gap >= math.log(2.2):
        low_med = median(sx[:best_k])
        high_med = median(sx[best_k:])
        # A low group interleaved with the high group in time is floor
        # (a step's pre-baseline can never appear after the step). A low
        # group that is only a time-prefix of the series is ambiguous
        # with a genuine step, so it needs a much bigger ratio to be
        # called floor; a suffix low group is an inactive tail.
        low_times = [ts[i] for i in order[:best_k]]
        high_times = [ts[i] for i in order[best_k:]]
        interleaved = max(low_times) > min(high_times) + 1.0
        need = math.log(4.0) if interleaved else math.log(6.0)
        if low_med <= high_med - need:
            for i in order[:best_k]:
                active[i] = False

    # Local dip test, two passes. A reading is floor when it sits far below
    # the 80th percentile of its nearest active neighbours on either side
    # (a side only counts with >= 3 readings, so a genuine pre-step reading
    # keeps its own low side as reference).
    for _ in range(2):
        idx = [i for i in range(n) if active[i]]
        pos = {v: p for p, v in enumerate(idx)}
        drop = []
        for p, i in enumerate(idx):
            before = [xs[j] for j in idx[max(0, p - 6):p]]
            after = [xs[j] for j in idx[p + 1:p + 7]]
            refs = []
            if len(before) >= 3:
                refs.append(quantile(before, 0.8))
            if len(after) >= 3:
                refs.append(quantile(after, 0.8))
            if not refs:
                continue
            ref = min(refs)
            if xs[i] < ref - math.log(1.0 / 0.45):
                drop.append(i)
        if not drop:
            break
        for i in drop:
            active[i] = False

    # ---------- 2. glitch removal (isolated single-reading outliers) ----------
    glitch = [False] * n
    idx = [i for i in range(n) if active[i]]
    for p, i in enumerate(idx):
        neigh = [xs[j] for j in idx[max(0, p - 2):p]]
        neigh += [xs[j] for j in idx[p + 1:p + 3]]
        if len(neigh) < 2:
            continue
        med = median(neigh)
        if xs[i] > med + math.log(2.5) or xs[i] < med - math.log(2.5):
            glitch[i] = True

    # ---------- 3. rules A / B on the non-floor set (glitches count) ----------
    act = [i for i in range(n) if active[i]]
    if len(act) < 15:
        return "insufficient_data", None
    if ts[act[-1]] - ts[act[0]] < 14.0:
        return "insufficient_data", None

    clean = [i for i in act if not glitch[i]]
    if len(clean) < 15:  # cleaning must never starve the analysis
        clean = list(act)
    ct = [ts[i] for i in clean]
    cx = [xs[i] for i in clean]
    m = len(ct)

    # ---------- 4. baseline and noise ----------
    # Baseline: median of the first 15 readings with the top 2 dropped,
    # so a brief restart transient in the first readings cannot inflate
    # it, while operating levels average out (the first 6 alone can sit
    # on one level). The first 6 readings are guaranteed pre-onset; the
    # first 15 are used only for a central level.
    first_n = sorted(cx[:15])
    if len(first_n) > 4:
        first_n = first_n[:-2]
    base = median(first_n)
    smooth = rolling_median(cx, 9)
    resid = [abs(cx[i] - smooth[i]) for i in range(m)]
    sigma = max(0.02, 1.4826 * median(resid))
    sig2 = sigma * sigma

    # ---------- helper: level of the tail ----------
    def tail_level(frac=0.15):
        k = max(5, int(m * frac))
        return median(cx[m - k:])

    late = tail_level()

    # ---------- 4b. rule C (standalone): a departure confined to the very
    # tail, with only 2-5 elevated readings and under 7 days from the
    # midpoint between the last pre-departure reading and the first
    # elevated tail reading to the last active reading. ----------
    elev_thr = base + math.log(1.35)
    # suffix run of elevated readings, allowing one dip reading inside
    suf = []
    dip_used = False
    for i in range(m - 1, -1, -1):
        if cx[i] > elev_thr:
            suf.append(i)
        elif not dip_used and suf:
            dip_used = True
        else:
            break
    suf = sorted(suf)
    if 2 <= len(suf) <= 5 and suf and suf[-1] == m - 1:
        first_e = suf[0]
        if first_e > 0:
            # the departure must be confined to the tail: the readings
            # just before it sit at the baseline (a noisy step's tail
            # does not qualify)
            pre_tail = cx[max(0, first_e - 8):first_e]
            confined = (len(pre_tail) >= 3
                        and median(pre_tail) <= base + math.log(1.2))
            mid = 0.5 * (ct[first_e - 1] + ct[first_e])
            if confined and ct[-1] - mid < 7.0:
                tail_level = median([cx[q] for q in suf])
                # a return to an earlier high regime does not trigger C
                near = [q for q in range(first_e)
                        if abs(smooth[q] - tail_level) < math.log(1.12)]
                regime = (len(near) >= 4 and near
                          and (ct[near[-1]] - ct[near[0]] >= 4.0))
                if not regime:
                    return "insufficient_data", None

    # ---------- 5. spike check (on raw values: a short spike is diluted
    # by any rolling median, so detect runs of elevated readings) ----------
    def spike_onset_for(run):
        """Onset of a spike run: midpoint between the last non-elevated
        reading before the run and the run's first reading."""
        i0 = run[0]
        if i0 == 0:
            return ct[0]
        return 0.5 * (ct[i0 - 1] + ct[i0])

    debug = os.environ.get("MAKEFUN_DEBUG")
    spike = None  # (onset, run_start_index)
    i = 0
    while i < m:
        # local pre level: median of the 8 readings before i
        pre_lo = max(0, i - 8)
        local_pre = median(cx[pre_lo:i]) if i - pre_lo >= 3 else base
        if cx[i] > local_pre + math.log(1.5):
            j = i
            while j + 1 < m and cx[j + 1] > local_pre + math.log(1.35):
                j += 1
            run = list(range(i, j + 1))
            # Trim a recovery tail the run swallowed: after the peak the
            # values must fall back toward the pre level; drop trailing
            # readings while the tail's typical level sits below 55% of
            # the way back from the peak (a single noisy reading must
            # not block the trim).
            peak_max = max(cx[q] for q in run)
            fall_thr = local_pre + 0.55 * (peak_max - local_pre)
            while len(run) >= 5 and median([cx[q] for q in run[-5:]]) < fall_thr:
                run.pop()
            run_span = ct[run[-1]] - ct[run[0]]
            # robust peak (75th percentile, not the max: one high reading
            # must not turn a step's plateau into a spike)
            peak = quantile([cx[q] for q in run], 0.75)
            # recovery: the readings after the run fall back toward the
            # pre level (closer to it than to the peak, in log space),
            # and the run's typical level sits well above the recovered
            # level (a step's plateau does not).
            after = cx[run[-1] + 1:min(m, run[-1] + 9)]
            rec_level = median(after) if len(after) >= 3 else None
            recovered = (
                rec_level is not None
                and (rec_level - local_pre) < 0.6 * (peak - local_pre)
                and rec_level - local_pre <= math.log(1.8)
            )
            # a restart transient (brief elevation right after a long
            # gap / inactive period) is not a spike
            gap_before = ct[i] - ct[i - 1] if i > 0 else 0.0
            transient = gap_before > 5.0 and run_span < 4.0
            if debug:
                sys.stderr.write(
                    "spike-cand t=%.1f..%.1f n=%d span=%.1f peak=%.2f "
                    "rec=%s transient=%s\n" % (
                        ct[i], ct[run[-1]], len(run), run_span,
                        math.exp(peak - local_pre),
                        ("%.2f" % math.exp(rec_level - local_pre))
                        if rec_level is not None else None, transient))
            if (
                len(run) >= 2
                and run_span >= 1.5
                and peak - local_pre >= math.log(1.8)
                and recovered
                and not transient
            ):
                spike = (spike_onset_for(run), i)
                break
            i = j + 1
        else:
            i += 1
    if spike is not None:
        onset, run_i = spike
        pre = [q for q in range(m) if ct[q] < onset]
        post = [q for q in range(m) if ct[q] >= onset]
        if (
            len(pre) >= 6
            and len(post) >= 7
            and pre
            and post
            and ct[pre[-1]] - ct[pre[0]] >= 10.0
            and ct[post[-1]] - ct[post[0]] >= 14.0
        ):
            return "spike_recovery", round(min(max(onset, ct[0]), ct[-1]), 4)
        # a clear spike that cannot be confirmed is insufficient data,
        # not a change we can stand behind
        return "insufficient_data", None

    # ---------- 6. changepoint scan (step and rise models) ----------
    # Prefix sums of x, x^2, u, u^2, u*x with u = t - t0.
    t0 = ct[0]
    u = [c - t0 for c in ct]
    px = [0.0] * (m + 1)
    px2 = [0.0] * (m + 1)
    pu = [0.0] * (m + 1)
    pu2 = [0.0] * (m + 1)
    pu3 = [0.0] * (m + 1)
    pu4 = [0.0] * (m + 1)
    pux = [0.0] * (m + 1)
    pu2x = [0.0] * (m + 1)
    ps = [0.0] * (m + 1)   # prefix sums of the smoothed series (for
    pus = [0.0] * (m + 1)  # the local-slope estimator in rise_onset)
    for i in range(m):
        px[i + 1] = px[i] + cx[i]
        px2[i + 1] = px2[i] + cx[i] * cx[i]
        pu[i + 1] = pu[i] + u[i]
        pu2[i + 1] = pu2[i] + u[i] * u[i]
        pu3[i + 1] = pu3[i] + u[i] ** 3
        pu4[i + 1] = pu4[i] + u[i] ** 4
        pux[i + 1] = pux[i] + u[i] * cx[i]
        pu2x[i + 1] = pu2x[i] + u[i] * u[i] * cx[i]
        ps[i + 1] = ps[i] + smooth[i]
        pus[i + 1] = pus[i] + u[i] * smooth[i]

    def sse_const(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s1 = px[b] - px[a]
        s2 = px2[b] - px2[a]
        v = s2 - s1 * s1 / cnt
        return v if v > 0.0 else 0.0

    def sse_lin(a, b):
        cnt = b - a
        if cnt <= 1:
            return 0.0
        s1 = px[b] - px[a]
        s2 = px2[b] - px2[a]
        su = pu[b] - pu[a]
        suu = pu2[b] - pu2[a]
        sux = pux[b] - pux[a]
        den = cnt * suu - su * su
        if den <= 1e-9:
            return sse_const(a, b)
        beta = (cnt * sux - su * s1) / den
        alpha = (s1 - beta * su) / cnt
        v = s2 - alpha * s1 - beta * sux
        return v if v > 0.0 else 0.0

    def sse_hinge(a, b, l0, uk):
        """SSE of x ~ l0 + beta*(u - uk) on [a, b), beta >= 0 (a ramp that
        departs from the pre level, not a free line that can absorb a
        level shift before the real onset)."""
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s1 = px[b] - px[a]
        s2 = px2[b] - px2[a]
        su = pu[b] - pu[a]
        suu = pu2[b] - pu2[a]
        sux = pux[b] - pux[a]
        sd = su - cnt * uk
        sd2 = suu - 2.0 * uk * su + cnt * uk * uk
        sdx = sux - uk * s1
        base_sse = s2 - 2.0 * l0 * s1 + cnt * l0 * l0
        if sd2 <= 1e-9:
            return base_sse if base_sse > 0.0 else 0.0
        num = sdx - l0 * sd
        beta = num / sd2
        if beta <= 0.0:
            return base_sse if base_sse > 0.0 else 0.0
        v = base_sse - num * num / sd2
        return v if v > 0.0 else 0.0

    def sse_quad_hinge(a, b, l0, uk):
        """SSE of x ~ l0 + beta*d + gamma*d^2 on [a, b), d = u - uk,
        beta, gamma >= 0: an accelerating rise. Falls back to the
        linear hinge when the quadratic term does not help."""
        cnt = b - a
        if cnt <= 2:
            return sse_hinge(a, b, l0, uk)
        s1 = px[b] - px[a]
        s2 = px2[b] - px2[a]
        su = pu[b] - pu[a]
        suu = pu2[b] - pu2[a]
        suu3 = pu3[b] - pu3[a]
        suu4 = pu4[b] - pu4[a]
        sux = pux[b] - pux[a]
        suu2x = pu2x[b] - pu2x[a]
        uk2 = uk * uk
        uk3 = uk2 * uk
        sd = su - cnt * uk
        sd2 = suu - 2.0 * uk * su + cnt * uk2
        sd3 = suu3 - 3.0 * uk * suu + 3.0 * uk2 * su - cnt * uk3
        sd4 = suu4 - 4.0 * uk * suu3 + 6.0 * uk2 * suu - 4.0 * uk3 * su + cnt * uk2 * uk2
        sdx = sux - uk * s1
        sd2x = suu2x - 2.0 * uk * sux + uk2 * s1
        syy = s2 - 2.0 * l0 * s1 + cnt * l0 * l0
        r1 = sdx - l0 * sd
        r2 = sd2x - l0 * sd2
        det = sd2 * sd4 - sd3 * sd3
        if det <= 1e-9 or sd2 <= 1e-9:
            return sse_hinge(a, b, l0, uk)
        beta = (r1 * sd4 - r2 * sd3) / det
        gamma = (sd2 * r2 - sd3 * r1) / det
        if gamma >= 0.0:
            if beta < 0.0:
                return sse_hinge(a, b, l0, uk)
        else:
            # concave quadratic (a decelerating rise): accept only when
            # the fitted curve never decreases over the post segment
            span_d = u[b - 1] - uk
            if beta < 0.0 or beta + 2.0 * gamma * span_d < 0.0:
                return sse_hinge(a, b, l0, uk)
        v = syy - beta * r1 - gamma * r2
        return v if v > 0.0 else 0.0

    sse_all = sse_const(0, m)
    best_step = (float("inf"), -1, 0.0, 0.0)  # (sse, k, L0, L1)
    best_rise = (float("inf"), -1, 0.0, 0.0, 0.0)  # (sse, k, L0, y0, y1)
    # Scan splits on a strided grid: with dense sampling, adjacent
    # readings are minutes apart and the onset tolerance is +/-4 days,
    # so ~3000 candidates (roughly one per day on a 10-year series)
    # lose nothing and keep the scan O(3000) at n=30000.
    stride = max(1, (m - 12) // 3000)
    for k in range(6, m - 6, stride):
        if ct[k - 1] - ct[0] < 10.0:
            continue
        if ct[m - 1] - ct[k] < 14.0:
            continue
        s_step = sse_const(0, k) + sse_const(k, m)
        if s_step < best_step[0]:
            l0 = (px[k] - px[0]) / k
            l1 = (px[m] - px[k]) / (m - k)
            best_step = (s_step, k, l0, l1)
        l0k = (px[k] - px[0]) / k
        s_rise = sse_const(0, k) + min(sse_hinge(k, m, l0k, u[k]),
                                        sse_quad_hinge(k, m, l0k, u[k]))
        if s_rise < best_rise[0]:
            cnt = m - k
            s1 = px[m] - px[k]
            su = pu[m] - pu[k]
            suu = pu2[m] - pu2[k]
            sux = pux[m] - pux[k]
            den = cnt * suu - su * su
            if den <= 1e-9:
                beta = 0.0
                alpha = s1 / cnt
            else:
                beta = (cnt * sux - su * s1) / den
                alpha = (s1 - beta * su) / cnt
            y0 = alpha + beta * u[k]
            y1 = alpha + beta * u[m - 1]
            best_rise = (s_rise, k, l0k, y0, y1)

    # ---------- 7. decide ----------
    def confirm(k):
        """Confirmation counts/spans for a split at index k."""
        pre_n = k
        post_n = m - k
        pre_span = ct[k - 1] - ct[0] if k > 1 else 0.0
        post_span = ct[m - 1] - ct[k] if k < m else 0.0
        return pre_n, post_n, pre_span, post_span

    def rise_onset(k, fallback):
        """Onset of a sustained rise. The changepoint split lands early
        when the rise emerges gradually, so average two local estimators:
        (a) first smoothed crossing of 1.3x the series-start baseline,
        (b) start of the first long run of clearly positive local slope
        (a level step's slope run is short; a rise's lasts for weeks)."""
        ests = []
        crossing = None
        # (a) threshold crossing, relative to the LOCAL pre level (the
        # 12 smoothed readings before the scan split): the series-start
        # baseline is skewed by operating levels and early transients,
        # and a level plateau can sit well above it (dev-1's plateau is
        # 1.27x its start baseline).
        local_pre = (median(smooth[max(0, k - 12):k]) if k >= 6 else base)
        thr_hi = local_pre + math.log(1.3)
        thr_lo = local_pre + math.log(1.2)
        # use the raw cleaned series (the median-9 smoother lags the
        # leading edge by days, worse when sampling is sparse); require
        # 3 of the next 4 readings to stay above the lower threshold so
        # a cycle peak does not trigger it
        for j in range(1, m):
            if cx[j] > thr_hi:
                nxt = cx[j:min(m, j + 4)]
                if sum(1 for s in nxt if s > thr_lo) >= 3:
                    crossing = 0.5 * (ct[j - 1] + ct[j])
                    ests.append(crossing)
                    break
        # (b) sustained positive local slope (centered +-6 reading
        # window), via the prefix sums: O(1) per reading, same
        # regression slope as the explicit window fit.
        win = 6
        slopes = [None] * m
        for i in range(m):
            lo = max(0, i - win)
            hi = min(m, i + win + 1)
            cnt = hi - lo
            if cnt < 5:
                continue
            su = pu[hi] - pu[lo]
            suu = pu2[hi] - pu2[lo]
            ss = ps[hi] - ps[lo]
            sus = pus[hi] - pus[lo]
            den = cnt * suu - su * su
            if den <= 1e-9:
                continue
            slopes[i] = (cnt * sus - su * ss) / den
        pre_slopes = [s for s in slopes[:max(1, k)] if s is not None]
        med_pre = median(pre_slopes) if pre_slopes else 0.0
        sd_slope = (1.4826 * median([abs(s - med_pre) for s in pre_slopes])
                    if pre_slopes else 0.0)
        # operating levels make the pre-period slopes noisy; cap the
        # threshold so a genuine rise (log-slope ~0.02-0.03/day) is
        # still seen, while a level switch's slope run is too short
        thr_slope = min(0.02, max(0.012, 2.5 * sd_slope))
        start = max(0, k - 15)
        run = None
        i = start
        while i < m:
            if slopes[i] is not None and slopes[i] > thr_slope:
                j = i
                while j + 1 < m and slopes[j + 1] is not None \
                        and slopes[j + 1] > thr_slope:
                    j += 1
                if ct[j] - ct[i] >= 12.0:
                    run = i
                    break
                i = j + 1
            else:
                i += 1
        if run is not None:
            ests.append(ct[run])
        if not ests:
            return fallback
        # Take the MEDIAN of all available estimators (scan split,
        # threshold crossing, slope-run start): any one of them can be
        # thrown off by operating levels or a slow start, and the median
        # is robust to a single outlier. A slow or accelerating rise is
        # detected late by the local estimators, so when the crossing
        # lands far after the split AND the rise accelerates, trust the
        # split instead (it used the whole post segment).
        k_mid = 0.5 * (ct[k - 1] + ct[k])
        post = cx[k:]
        third = max(1, len(post) // 4)
        d1 = median(post[third:2 * third]) - median(post[:third])
        d2 = median(post[3 * third:]) - median(post[2 * third:3 * third])
        accelerating = d2 > 1.2 * d1
        if debug:
            sys.stderr.write(
                "rise_onset: k_mid=%.1f crossing=%s slope_est=%s "
                "d1=%.2f d2=%.2f accel=%s\n" % (
                    k_mid, ("%.1f" % crossing) if crossing is not None else None,
                    ("%.1f" % ests[-1]) if len(ests) > 1 else None,
                    d1, d2, accelerating))
        if crossing is not None and crossing - k_mid > 12.0 and accelerating:
            return min(max(k_mid, ct[0]), ct[-1])
        all_ests = [k_mid] + ests
        all_ests.sort()
        if len(all_ests) == 2:
            est = 0.5 * (all_ests[0] + all_ests[1])
        else:
            est = all_ests[len(all_ests) // 2]
        # The slope-run start is the most direct onset evidence; when
        # it clearly precedes the other two estimators (operating levels
        # bias both the scan split and the crossing late), trust it.
        if len(ests) == 2 and ests[1] < est - 3.0:
            est = ests[1]
        return min(max(est, ct[0]), ct[-1])

    def regime_return(k, late_level):
        """True when the late level already appeared for a sustained
        stretch in the first half of the pre-onset period: a return to
        an earlier regime, not a new change."""
        half_t = ct[0] + 0.5 * (ct[k - 1] - ct[0])
        near = [i for i in range(k)
                if ct[i] <= half_t
                and abs(smooth[i] - late_level) < math.log(1.12)]
        return (len(near) >= 4 and near
                and (ct[near[-1]] - ct[near[0]] >= 4.0))

    def post_check(k, l0):
        """Confirmation for a change split at k: 'ok', 'insufficient'
        (a departure that cannot be confirmed), or 'transient' (the
        late level faded back to the pre level)."""
        pre_n, post_n, pre_span, post_span = confirm(k)
        if late - l0 < 0.12:
            return "transient"
        if post_n < 7 or post_span < 14.0:
            return "insufficient"
        return "ok"

    # Rise candidate: magnitude from the free-linear end level, slope
    # from the post segment's own first/last thirds (robust to a
    # decelerating rise whose free-linear endpoints understate it).
    rise_ok = False
    rise_k = rise_l0 = 0.0
    if best_rise[1] > 0:
        _, rise_k, rise_l0, y0, y1 = best_rise
        post = cx[rise_k:]
        third = max(1, len(post) // 3)
        rise_slope = median(post[-third:]) - median(post[:third])
        rise_ok = (
            y1 - rise_l0 >= 0.25
            and rise_slope >= 0.15
            and (sse_all - best_rise[0]) > 25.0 * sig2
        )
    step_ok = False
    step_k = step_l0 = step_l1 = 0.0
    if best_step[1] > 0:
        _, step_k, step_l0, step_l1 = best_step
        step_ok = (
            step_l1 - step_l0 >= 0.16
            and (sse_all - best_step[0]) > 25.0 * sig2
        )

    if debug:
        sys.stderr.write(
            "decide: rise_ok=%s k=%s sse_r=%.2f y1-l0=%.2f | step_ok=%s k=%s "
            "sse_s=%.2f mag=%.2f | sse_all=%.2f sig2=%.5f base=%.3f late=%.3f "
            "n=%d\n" % (
                rise_ok, best_rise[1] if best_rise[1] > 0 else None,
                best_rise[0],
                (best_rise[4] - best_rise[2]) if best_rise[1] > 0 else 0.0,
                step_ok, best_step[1] if best_step[1] > 0 else None,
                best_step[0],
                (best_step[3] - best_step[2]) if best_step[1] > 0 else 0.0,
                sse_all, sig2, math.exp(base), math.exp(late), m))

    if rise_ok and best_rise[0] < 0.9 * best_step[0]:
        verdict = post_check(rise_k, rise_l0)
        if verdict == "transient":
            return "no_change", None
        if verdict == "insufficient":
            return "insufficient_data", None
        if regime_return(rise_k, late):
            return "no_change", None
        onset = rise_onset(rise_k, 0.5 * (ct[rise_k - 1] + ct[rise_k]))
        return "sustained_rise", round(min(max(onset, ct[0]), ct[-1]), 4)

    if step_ok:
        verdict = post_check(step_k, step_l0)
        if verdict == "transient":
            return "no_change", None
        if verdict == "insufficient":
            return "insufficient_data", None
        if regime_return(step_k, late):
            return "no_change", None
        onset = 0.5 * (ct[step_k - 1] + ct[step_k])
        return "step_stable", round(min(max(onset, ct[0]), ct[-1]), 4)

    if rise_ok:
        verdict = post_check(rise_k, rise_l0)
        if verdict == "transient":
            return "no_change", None
        if verdict == "insufficient":
            return "insufficient_data", None
        if regime_return(rise_k, late):
            return "no_change", None
        onset = rise_onset(rise_k, 0.5 * (ct[rise_k - 1] + ct[rise_k]))
        return "sustained_rise", round(min(max(onset, ct[0]), ct[-1]), 4)

    return "no_change", None


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
