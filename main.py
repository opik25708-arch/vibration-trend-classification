#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<stem>.in and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<stem>.out.  Standard library only.

Method (all work in log10 amplitude, where the baseline, the low
inactive floor and glitches are separated by orders of magnitude):
  1. separate low inactive-floor readings from active readings
     (largest log gap, else 2-means with an interleaving guard);
  2. drop isolated glitches for level estimation (they still count
     as active readings for the insufficient-data rules);
  3. apply insufficient-data rules A (count) and B (active span);
  4. look for a confirmed change on robust time bins: a spike
     (elevation then recovery), a step (flat new plateau) or a
     sustained rise (post-onset level keeps climbing);
  5. else apply rule C (a clear departure only at the very end,
     2-5 elevated readings, <7 days from its midpoint to the end);
  6. otherwise no_change.  Onset is the midpoint of the raw
     readings bracketing the first sustained departure.
"""
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    return statistics.median(xs)


def mad(xs, m=None):
    if not xs:
        return 0.0
    if m is None:
        m = median(xs)
    return median([abs(x - m) for x in xs])


# ---------------------------------------------------------------- active
def _two_means(xs):
    qs = statistics.quantiles(xs, n=10)
    lo, hi = qs[0], qs[8]
    for _ in range(60):
        a = [x for x in xs if abs(x - lo) <= abs(x - hi)]
        b = [x for x in xs if abs(x - lo) > abs(x - hi)]
        if not a or not b:
            break
        nlo, nhi = sum(a) / len(a), sum(b) / len(b)
        if abs(nlo - lo) < 1e-12 and abs(nhi - hi) < 1e-12:
            break
        lo, hi = nlo, nhi
    return lo, hi


def active_indices(logy, times):
    """Return indices of active readings (floor readings excluded)."""
    n = len(logy)
    if n < 4:
        return list(range(n))
    s = sorted(logy)
    # Largest gap in the sorted log values: floor vs active is a
    # wide empty band, while a genuine trend is densely sampled.
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_gap >= 0.35 and 2 <= best_i + 1 <= n - 4:
        thr = 0.5 * (s[best_i] + s[best_i + 1])
        return [i for i in range(n) if logy[i] > thr]
    # No wide gap: fall back to 2-means, but only when the low
    # cluster is interleaved in time with the high one (a floor
    # that is sampled all along), not a contiguous early segment
    # (which is just the start of a rise / the low side of a step).
    lo, hi = _two_means(logy)
    if hi - lo >= 0.5:
        thr = 0.5 * (lo + hi)
        low = [i for i in range(n) if logy[i] <= thr]
        high = [i for i in range(n) if logy[i] > thr]
        if len(low) >= 3 and len(high) >= 4:
            t_lo = [times[i] for i in low]
            interior = sum(1 for i in low
                           if times[i] > min(times[j] for j in high)
                           and times[i] < max(times[j] for j in high))
            if interior >= 0.3 * len(low):
                return high
    return list(range(n))


# ---------------------------------------------------------------- glitches
def remove_glitches(ts, ys):
    """Drop isolated single points far from both neighbours.

    A point is a glitch when it is >0.35 dex away from the median
    of up to 3 active neighbours on each side, while those two
    medians agree within 0.2 dex.  A run of >=2 deviating points
    (a transient, a ramp) is never a glitch.
    """
    n = len(ys)
    keep = []
    for i in range(n):
        left = ys[max(0, i - 3):i]
        right = ys[i + 1:i + 4]
        if left and right:
            ml, mr = median(left), median(right)
            if abs(ml - mr) <= 0.20 and abs(ys[i] - ml) > 0.35 \
                    and abs(ys[i] - mr) > 0.35:
                continue
        keep.append(i)
    return [(ts[i], ys[i]) for i in keep]


# ---------------------------------------------------------------- bins
def make_bins(pts, target=25):
    """Equal-count bins; each bin is (centre time, median log, count,
    first time, last time)."""
    n = len(pts)
    if n == 0:
        return []
    nb = max(4, min(target, n // 3)) if n >= 12 else max(2, n // 2)
    size = max(1, n // nb)
    bins = []
    i = 0
    while i < n:
        j = min(n, i + size)
        seg = pts[i:j]
        bins.append((median([t for t, _ in seg]),
                     median([y for _, y in seg]), len(seg),
                     seg[0][0], seg[-1][0]))
        i = j
    return bins


def first_departure(pts, base, thr, stay=None, min_run=3,
                    earliest_time=None):
    """Earliest index whose rolling median (next min_run points)
    exceeds base+thr and whose following points stay elevated.

    `stay` is the level the following 9 points' median must still
    exceed.  For a step it is the midpoint between the old and
    new levels, which is what rejects a brief restart transient:
    the transient is high for a few readings and then falls back
    to near the old baseline, well below the new plateau, while
    a genuine step stays at the new level.  For a rise/spike it
    defaults to just under base+thr.

    `earliest_time`: only consider departures at or after this
    time.  The onset of a change found by a split belongs near
    that split; searching from the very start of the series
    would let an unrelated early transient (e.g. at day 4, when
    the step is at day 74) be reported as the onset.
    """
    if stay is None:
        stay = base + thr * 0.8
    n = len(pts)
    for i in range(n - min_run + 1):
        if earliest_time is not None and pts[i][0] < earliest_time:
            continue
        win = [y for _, y in pts[i:i + min_run]]
        if median(win) <= base + thr:
            continue
        follow = [y for _, y in pts[i + min_run:i + min_run + 9]]
        if follow and median(follow) <= stay:
            continue
        return i
    return None


def onset_between(pts, i):
    if i is None or i >= len(pts):
        return None
    if i == 0:
        return pts[0][0]
    return 0.5 * (pts[i - 1][0] + pts[i][0])


# ---------------------------------------------------------------- classify
def classify(times, values):
    n = len(times)
    logy = [math.log10(v) if v > 0 else -9.0 for v in values]
    act_idx = active_indices(logy, times)
    act = [(times[i], logy[i]) for i in act_idx]
    if len(act) < 15:
        return "insufficient_data", None
    if act[-1][0] - act[0][0] < 14.0:
        return "insufficient_data", None

    pts = remove_glitches([t for t, _ in act], [y for _, y in act])
    if len(pts) < 15:
        return "insufficient_data", None

    base_all = median([y for _, y in pts[:max(6, len(pts) // 4)]])
    bins = make_bins(pts)
    nb = len(bins)
    if nb < 4:
        return "no_change", None
    base = median([b[1] for b in bins[:3]])
    noise = max(0.01, mad([y for _, y in pts], median([y for _, y in pts])))

    # ---- spike: a run of bins well above base, then recovery ----
    spike = None
    for a in range(1, nb - 1):
        if bins[a][1] < base + 0.15:
            continue
        b = a
        while b + 1 < nb and bins[b + 1][1] >= base + 0.12:
            b += 1
        # elevated bins a..b, recovery bins after b
        if b + 1 >= nb:
            continue
        rec = median([x[1] for x in bins[b + 1:]])
        peak = max(x[1] for x in bins[a:b + 1])
        # Recovery must be most of the way back: at most half
        # the peak elevation (and at most 0.12 dex).  A plain
        # step whose size is under 0.15 dex would otherwise
        # count as "recovered" under a fixed threshold.
        if peak < base + 0.15 or rec > base + min(0.12, 0.5 * (peak - base)):
            continue
        # point-level validation: pre-onset and post-onset groups
        t_on = bins[a][3]
        pre = [p for p in pts if p[0] < t_on]
        post = [p for p in pts if p[0] >= t_on]
        elev = [p for p in pts if bins[a][3] <= p[0] <= bins[b][4]]
        if len(pre) >= 6 and pre[-1][0] - pre[0][0] >= 10.0 \
                and len(post) >= 7 and post[-1][0] - post[0][0] >= 14.0 \
                and len(elev) >= 5 and elev[-1][0] - elev[0][0] >= 1.0:
            spike = (a, b, t_on)
            break
    if spike is None:
        # Point-level fallback: a contiguous run of elevated
        # readings (bin medians can dilute a short spike when
        # its bin also holds recovery readings).
        i = 0
        while i < len(pts):
            if pts[i][1] < base + 0.15:
                i += 1
                continue
            j = i
            while j + 1 < len(pts) and pts[j + 1][1] >= base + 0.12:
                j += 1
            elev = pts[i:j + 1]
            pre = pts[:i]
            post = pts[j + 1:]
            peak_e = median([y for _, y in elev])
            if len(elev) >= 4 and elev[-1][0] - elev[0][0] >= 1.0 \
                    and len(pre) >= 6 and pre[-1][0] - pre[0][0] >= 10.0 \
                    and len(post) >= 7 \
                    and post[-1][0] - elev[0][0] >= 14.0 \
                    and median([y for _, y in post]) <= base + min(
                        0.12, 0.5 * (peak_e - base)):
                spike = (None, None, elev[0][0])
                break
            i = j + 1
    if spike is not None:
        a, b, t_on = spike
        idx = first_departure(pts, base, 0.10,
                              earliest_time=t_on - 10.0)
        on = onset_between(pts, idx)
        if on is None:
            on = t_on
        return "spike_recovery", on

    # ---- step / rise: best bin split by median level ----
    best = None  # (improvement, split_bin, pre_med, post_med)
    total_med = median([y for _, y in pts])
    total_cost = sum(abs(y - total_med) for _, y in pts)
    for k in range(2, nb - 1):
        pre_b, post_b = bins[:k], bins[k:]
        pre_pts = [p for p in pts if p[0] < post_b[0][3]]
        post_pts = [p for p in pts if p[0] >= post_b[0][3]]
        if len(pre_pts) < 6 or len(post_pts) < 7:
            continue
        if pre_pts[-1][0] - pre_pts[0][0] < 10.0:
            continue
        if post_pts[-1][0] - post_pts[0][0] < 14.0:
            continue
        m1 = median([x[1] for x in pre_b])
        m2 = median([x[1] for x in post_b])
        d = m2 - m1
        if d < 0.055:
            continue
        cost = sum(abs(y - m1) for _, y in pre_pts) \
            + sum(abs(y - m2) for _, y in post_pts)
        imp = total_cost - cost
        if best is None or imp > best[0]:
            best = (imp, k, m1, m2, pre_pts, post_pts)
    if best is not None:
        _, _, m1, m2, pre_pts, post_pts = best
        d = m2 - m1
        # sustained fraction: most post points above the old level
        frac = sum(1 for _, y in post_pts if y > m1 + 0.03) / len(post_pts)
        if frac >= 0.6:
            # rise vs step: does the post level keep climbing?
            third = max(1, len(post_pts) // 3)
            first_post = median([y for _, y in post_pts[:third]])
            last_post = median([y for _, y in post_pts[-third:]])
            rise_amt = last_post - first_post
            # slope over the last half of the post segment
            half = post_pts[len(post_pts) // 2:]
            slope = 0.0
            if len(half) >= 4 and half[-1][0] > half[0][0]:
                slope = (median([y for _, y in half[len(half) // 2:]])
                         - median([y for _, y in half[:len(half) // 2]])) \
                    / max(1.0, half[-1][0] - half[0][0])
            split_t = post_pts[0][0]
            if rise_amt >= 0.15 or (rise_amt >= 0.10 and slope > 0.0005):
                idx = first_departure(pts, m1, 0.06,
                                      earliest_time=split_t - 25.0)
                if idx is None:
                    idx = first_departure(pts, m1, 0.05)
                on = onset_between(pts, idx)
                # A slow rise crosses a fixed threshold days after
                # it starts, so also extrapolate the early post
                # trend back to the old baseline and average the
                # two estimates (a fast rise's extrapolation lands
                # close to the crossing anyway).
                early = post_pts[:max(5, len(post_pts) // 3)]
                if len(early) >= 5 and on is not None:
                    n_e = len(early)
                    mx = sum(p[0] for p in early) / n_e
                    my = sum(p[1] for p in early) / n_e
                    den = sum((p[0] - mx) ** 2 for p in early)
                    if den > 0:
                        sl = sum((p[0] - mx) * (p[1] - my)
                                 for p in early) / den
                        if sl > 0.001:
                            t_cross = mx + (m1 - my) / sl
                            if split_t - 25.0 <= t_cross <= split_t:
                                on = 0.5 * (on + t_cross)
                return "sustained_rise", on
            idx = first_departure(pts, m1, 0.5 * d,
                                  stay=0.5 * (m1 + m2),
                                  earliest_time=split_t - 20.0)
            if idx is None:
                idx = first_departure(pts, m1, 0.5 * d,
                                      stay=0.5 * (m1 + m2))
            return "step_stable", onset_between(pts, idx)

    # ---- rule C: clear departure only at the very end ----
    # last 2-5 active (glitch-free) points, elevated vs all before
    for k in (5, 4, 3, 2):
        if len(pts) <= k:
            continue
        tail = pts[-k:]
        before = pts[:-k]
        if len(before) < 6:
            continue
        bmed = median([y for _, y in before])
        tmed = median([y for _, y in tail])
        if tmed - bmed < 0.15:
            continue
        if min(y for _, y in tail) < bmed + 0.08:
            continue
        mid = 0.5 * (before[-1][0] + tail[0][0])
        if tail[-1][0] - mid < 7.0:
            # a restart transient / lone glitch / return to an
            # earlier high regime does not trigger C: require the
            # tail to be a genuine new level, not a single spike
            return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for fname in files:
        stem = fname[:-3]
        with open(os.path.join(in_dir, fname), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        times = [float(x) for x in data["timestamps"]]
        values = [float(x) for x in data["values"]]
        label, onset = classify(times, values)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                onset = times[len(times) // 2]
            onset = min(max(onset, times[0]), times[-1])
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
