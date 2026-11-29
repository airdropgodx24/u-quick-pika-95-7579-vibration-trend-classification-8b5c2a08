import json
import math
import os
import statistics as st


def med(a):
    return st.median(a)


def active_mask(lv):
    """Split log10 values into active vs low inactive floor readings.

    Two-means clustering on the log values, accepted only when the lower
    cluster is a tight, well-separated floor. Isolated low readings between
    active neighbours count as active-period glitches (kept for counting and
    timing, flagged so value statistics can skip them).
    Returns (is_active, is_floor_glitch) lists of bools.
    """
    n = len(lv)
    s = sorted(lv)
    lo = s[max(0, n // 10)]
    hi = s[min(n - 1, (9 * n) // 10)]
    if hi - lo < 0.4:
        return [True] * n, [False] * n
    for _ in range(60):
        grp_lo = [x for x in lv if abs(x - lo) <= abs(x - hi)]
        grp_hi = [x for x in lv if abs(x - lo) > abs(x - hi)]
        if not grp_lo or not grp_hi:
            break
        nlo, nhi = sum(grp_lo) / len(grp_lo), sum(grp_hi) / len(grp_hi)
        if abs(nlo - lo) < 1e-12 and abs(nhi - hi) < 1e-12:
            lo, hi = nlo, nhi
            break
        lo, hi = nlo, nhi
    sep = hi - lo
    frac_lo = len(grp_lo) / n
    sd_lo = st.pstdev(grp_lo) if len(grp_lo) > 1 else 0.0
    if sep < 0.4 or not (0.03 <= frac_lo <= 0.75) or sd_lo > 0.45 * sep:
        return [True] * n, [False] * n
    thr = (lo + hi) / 2.0
    act = [x > thr for x in lv]
    glitch = [False] * n
    for i in range(n):
        if not act[i]:
            prev_act = any(act[max(0, i - 2):i])
            next_act = any(act[i + 1:i + 3])
            run = 1
            j = i - 1
            while j >= 0 and not act[j]:
                run += 1
                j -= 1
            j = i + 1
            while j < n and not act[j]:
                run += 1
                j += 1
            if prev_act and next_act and run <= 2:
                act[i] = True
                glitch[i] = True
    return act, glitch


def drop_glitches(t, y):
    """Median-filter glitch removal on the active series (value stats only)."""
    n = len(y)
    if n < 7:
        return [True] * n
    keep = [True] * n
    resid = []
    for i in range(n):
        w = y[max(0, i - 2):i + 3]
        resid.append(y[i] - med(w))
    mad = med([abs(r) for r in resid]) or 1e-9
    lim = max(0.35, 6.0 * 1.4826 * mad)
    for i in range(n):
        if abs(resid[i]) > lim:
            nb = [resid[j] for j in (i - 1, i + 1) if 0 <= j < n]
            if not nb or all(abs(r) <= lim for r in nb):
                keep[i] = False
    return keep


class Seg:
    """Prefix sums for O(1) const / linear segment least-squares costs."""

    def __init__(self, t, y):
        n = len(y)
        self.n = n
        self.pt = [0.0] * (n + 1)
        self.py = [0.0] * (n + 1)
        self.ptt = [0.0] * (n + 1)
        self.pty = [0.0] * (n + 1)
        self.pyy = [0.0] * (n + 1)
        for i in range(n):
            self.pt[i + 1] = self.pt[i] + t[i]
            self.py[i + 1] = self.py[i] + y[i]
            self.ptt[i + 1] = self.ptt[i] + t[i] * t[i]
            self.pty[i + 1] = self.pty[i] + t[i] * y[i]
            self.pyy[i + 1] = self.pyy[i] + y[i] * y[i]

    def const(self, a, b):
        m = b - a
        sy = self.py[b] - self.py[a]
        syy = self.pyy[b] - self.pyy[a]
        return max(syy - sy * sy / m, 0.0), sy / m

    def lin(self, a, b):
        m = b - a
        st_ = self.pt[b] - self.pt[a]
        sy = self.py[b] - self.py[a]
        stt = self.ptt[b] - self.ptt[a]
        sty = self.pty[b] - self.pty[a]
        syy = self.pyy[b] - self.pyy[a]
        den = m * stt - st_ * st_
        if den <= 1e-12:
            c, mu = self.const(a, b)
            return c, mu, 0.0
        slope = (m * sty - st_ * sy) / den
        icept = (sy - slope * st_) / m
        rss = syy - 2 * icept * sy - 2 * slope * sty + m * icept * icept \
            + 2 * icept * slope * st_ + slope * slope * stt
        return max(rss, 0.0), icept, slope


def bic(rss, n, p):
    return n * math.log(max(rss, 1e-12) / n) + p * math.log(n)


def fit_models(t, y):
    """Return best (bic, kind, breaks, info) over candidate segment models."""
    n = len(y)
    sg = Seg(t, y)
    step = max(1, n // 220)
    cand = list(range(6, n - 6, step))
    if not cand:
        return None
    results = []

    rss0, mu0 = sg.const(0, n)
    results.append((bic(rss0, n, 1), 'const', (), {'mu': mu0}))

    best = {}
    for j in cand:
        c1, m1 = sg.const(0, j)
        c2, m2 = sg.const(j, n)
        key = 'step'
        val = (bic(c1 + c2, n, 3), (j,), {'m1': m1, 'm2': m2})
        if key not in best or val[0] < best[key][0]:
            best[key] = val
        l2, ic2, sl2 = sg.lin(j, n)
        val = (bic(c1 + l2, n, 4), (j,), {'m1': m1, 'ic': ic2, 'sl': sl2})
        if 'rise' not in best or val[0] < best['rise'][0]:
            best['rise'] = val
    for k, (b, br, info) in best.items():
        results.append((b, k, br, info))

    # two-break models on the candidate grid
    pair_best = {}
    for ai, j in enumerate(cand):
        c1, m1 = sg.const(0, j)
        for k in cand[ai + 1:]:
            if k - j < 3 or n - k < 4:
                continue
            cm, mm = sg.const(j, k)
            c3, m3 = sg.const(k, n)
            val = (bic(c1 + cm + c3, n, 5), (j, k), {'m1': m1, 'mm': mm, 'm3': m3})
            if 'spike' not in pair_best or val[0] < pair_best['spike'][0]:
                pair_best['spike'] = val
            lm, icm, slm = sg.lin(j, k)
            val = (bic(c1 + lm + c3, n, 6), (j, k),
                   {'m1': m1, 'icm': icm, 'slm': slm, 'm3': m3})
            if 'ramp' not in pair_best or val[0] < pair_best['ramp'][0]:
                pair_best['ramp'] = val
            l3, ic3, sl3 = sg.lin(k, n)
            val = (bic(c1 + lm + l3, n, 7), (j, k),
                   {'m1': m1, 'icm': icm, 'slm': slm, 'ic3': ic3, 'sl3': sl3})
            if 'rise2' not in pair_best or val[0] < pair_best['rise2'][0]:
                pair_best['rise2'] = val
    for k, (b, br, info) in pair_best.items():
        results.append((b, k, br, info))

    results.sort(key=lambda r: r[0])
    return results, sg


def rise_onset_raw(ct, cr, j_hint):
    """Onset for a rise from a raw-space const|linear refit near the log-space
    break: the time the fitted rising line crosses the pre-change level."""
    n = len(cr)
    sg = Seg(ct, cr)
    lo = max(6, j_hint - 25)
    hi = min(n - 6, j_hint + 25)
    best = None
    for j in range(lo, hi + 1):
        c1, m1 = sg.const(0, j)
        l2, ic, sl = sg.lin(j, n)
        if sl <= 0:
            continue
        if best is None or c1 + l2 < best[0]:
            best = (c1 + l2, j, m1, ic, sl)
    log_mid = (ct[j_hint - 1] + ct[j_hint]) / 2.0
    if best is None:
        return log_mid
    _, j, m1, ic, sl = best
    cross = (m1 - ic) / sl
    cross = min(max(cross, ct[0]), ct[-1])
    # The log-space break runs early for a raw-linear rise and the raw-space
    # crossing runs late; the midpoint of the two brackets the departure.
    return (log_mid + cross) / 2.0


def classify(t_all, v_all):
    lv = [math.log10(max(v, 1e-12)) for v in v_all]
    act, fgl = active_mask(lv)
    at = [t for t, a in zip(t_all, act) if a]
    ay = [y for y, a in zip(lv, act) if a]
    afg = [g for g, a in zip(fgl, act) if a]
    # Rules A and B (count active incl. floor glitches)
    if len(at) < 15 or (at and at[-1] - at[0] < 14.0):
        return 'insufficient_data', None
    keep = drop_glitches(at, ay)
    arv = [v for v, a in zip(v_all, act) if a]
    ct = [t for t, k, g in zip(at, keep, afg) if k and not g]
    cy = [y for y, k, g in zip(ay, keep, afg) if k and not g]
    cr = [v for v, k, g in zip(arv, keep, afg) if k and not g]
    if len(ct) < 15:
        ct, cy, cr = at, ay, arv
    n = len(ct)
    # noise scale from first differences (robust)
    dif = [abs(cy[i + 1] - cy[i]) for i in range(n - 1)]
    sigma = (med(dif) / 0.954) if dif else 0.05
    sigma = max(sigma, 0.01)
    mat = max(0.055, 2.5 * sigma)

    fit = fit_models(ct, cy)
    label, onset = 'no_change', None
    if fit:
        results, sg = fit
        rss0, _ = sg.const(0, n)
        base_bic = bic(rss0, n, 1)

        def mid(j):
            return (ct[j - 1] + ct[j]) / 2.0

        def confirmed(j):
            return (j >= 6 and ct[j - 1] - ct[0] >= 10.0
                    and n - j >= 7 and ct[-1] - ct[j] >= 14.0)

        # Judge every model kind on its own validity; take the valid one
        # with the lowest BIC (results are sorted by BIC).
        for b, kind, br, info in results:
            if kind == 'const' or base_bic - b <= 10.0:
                continue
            if kind == 'step':
                j = br[0]
                d = info['m2'] - info['m1']
                se = sigma * math.sqrt(1.0 / j + 1.0 / (n - j))
                if d > mat and d > 4 * se and confirmed(j):
                    label, onset = 'step_stable', mid(j)
            elif kind == 'ramp':
                j, k = br
                d = info['m3'] - info['m1']
                if d > mat and info['slm'] > 0 and confirmed(j):
                    label, onset = 'step_stable', mid(j)
            elif kind in ('rise', 'rise2'):
                j = br[0]
                sl = info['sl3'] if kind == 'rise2' else info['sl']
                ic = info['ic3'] if kind == 'rise2' else info['ic']
                end_lvl = ic + sl * ct[-1]
                rise_amt = end_lvl - info['m1']
                if sl > 0 and rise_amt > mat and confirmed(j):
                    label = 'sustained_rise'
                    onset = rise_onset_raw(ct, cr, j)
            elif kind == 'spike':
                j, k = br
                elev = info['mm'] - info['m1']
                resid = info['m3'] - info['m1']
                span_mid = ct[k - 1] - ct[j]
                if (elev > mat and resid < 0.5 * elev and k - j >= 3
                        and span_mid >= 1.5 and confirmed(j)):
                    label, onset = 'spike_recovery', mid(j)
            if label != 'no_change':
                break
    if label != 'no_change':
        return label, onset

    # Rule C: clear upward departure only at the very end, 2-5 elevated
    # active readings (glitches excluded from the count, full active
    # timestamps used for the timing test).
    if n >= 12:
        base_n = min(25, n - 2)
        for kk in (5, 4, 3, 2):
            if n - kk < 8:
                continue
            tail = cy[n - kk:]
            pre = cy[max(0, n - kk - base_n):n - kk]
            if len(pre) < 6:
                continue
            mu_pre = med(pre)
            sd_pre = max(1.4826 * med([abs(x - mu_pre) for x in pre]), 0.02)
            thr = mu_pre + max(0.09, 3.5 * sd_pre)
            if all(x > thr for x in tail) and med(tail) - mu_pre > mat:
                earlier_high = any(
                    med(cy[max(0, i - 4):i + 1]) >= med(tail) - 0.05
                    for i in range(4, n - kk))
                if earlier_high:
                    break
                first_tail_t = ct[n - kk]
                last_pre_t = ct[n - kk - 1]
                midpoint = (last_pre_t + first_tail_t) / 2.0
                if at[-1] - midpoint < 7.0:
                    return 'insufficient_data', None
                break
    return 'no_change', None


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        stem = name[:-3]
        label, onset = 'no_change', None
        try:
            with open(os.path.join(in_dir, name), encoding='utf-8') as f:
                d = json.loads(f.readline())
            t = [float(x) for x in d['timestamps']]
            v = [float(x) for x in d['values']]
            label, onset = classify(t, v)
            if onset is not None:
                onset = min(max(onset, t[0]), t[-1])
        except Exception:
            label, onset = 'no_change', None
        out = json.dumps({'label': label, 'onset_time': onset})
        with open(os.path.join(out_dir, stem + '.out'), 'w', encoding='utf-8') as f:
            f.write(out + '\n')


if __name__ == '__main__':
    main()
