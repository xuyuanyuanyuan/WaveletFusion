"""Historical diagnostics for signed Haar features. None of these labels enter trading."""

from dataclasses import dataclass

import numpy as np

from .features import basis
from .portfolio import prefix


def effective_half_width(weights, valid):
    """Map predict's [T,N,2,16] scale weights to [T,N,2] mean half-widths.

    The last output axis is trend then detail. The widths are measured in
    sessions per block. Masked entries are NaN and must be excluded from
    daily medians and within-stock comparisons.
    """
    w = np.asarray(weights, dtype=float)
    mask = np.asarray(valid, dtype=bool)
    if mask.ndim != 2 or w.shape != (*mask.shape, 2, 16):
        raise ValueError("expected weights [T,N,2,16] and valid [T,N]")
    used = w[mask]
    if (not np.isfinite(used).all() or (used < 0).any()
            or not np.allclose(used.sum(-1), 1, rtol=0, atol=2e-6)):
        raise ValueError("eligible weights must be probability distributions")
    out = np.full((*mask.shape, 2), np.nan)
    out[mask] = used @ (basis() @ np.arange(1., 121.))
    return out


@dataclass(frozen=True)
class Path:
    total: np.ndarray
    vol: np.ndarray
    change: np.ndarray
    eligible: np.ndarray

    @property
    def direction(self):
        return np.sign(self.total)

    @property
    def pace(self):
        """+1 if the absolute slope increases, -1 if it decreases. Use on eligible paths."""
        return self.direction * np.sign(self.change)


def historical_path(returns, live, valid, days, window=20):
    """OLS slopes on two adjacent half windows. Every endpoint is decision day minus five.

    Inputs are aligned [date, stock] arrays. The two fits share the midpoint.
    The valid flag is evaluated on the decision date. History must be observable
    throughout the window, with both slopes pointing in the direction of the total.
    """
    r = np.asarray(returns, dtype=np.float64)
    days = np.asarray(days)
    if (r.ndim != 2 or np.shape(live) != r.shape or np.shape(valid) != r.shape
            or not isinstance(window, (int, np.integer)) or window < 2 or window % 2
            or days.ndim != 1 or not len(days) or days.dtype.kind not in 'iu'
            or days.min() < max(window, 120) + 4 or days.max() >= len(r)
            or np.any(days[1:] <= days[:-1])):
        raise ValueError("need aligned panels, an even window and sorted days with sufficient history")
    end = days.astype(np.int64) - 4  # prefix sum has a leading zero
    half = window // 2
    real = np.isfinite(r) & (r > -1)
    close = prefix(np.log1p(np.where(real, r, 0)))
    count = prefix(np.asarray(live, bool) & real)
    squares = prefix(np.where(np.isfinite(r), r, 0) ** 2)
    vol = np.sqrt(np.maximum((squares[end] - squares[end - 120]) / 120, 0))
    total = close[end] - close[end - window]
    time = np.arange(half + 1, dtype=float) - half / 2
    weights = time / (time @ time)

    def slope(last):
        return sum(w * close[last - half + i] for i, w in enumerate(weights))

    old, new = slope(end - half), slope(end)
    sign = np.sign(total)
    keep = (np.asarray(valid, bool)[days] & (count[end] - count[end - window] == window)
            & (vol > 1e-8) & (old * sign > 1e-12) & (new * sign > 1e-12)
            & (np.abs(new - old) > 1e-12))
    return Path(total, vol, new - old, keep)


def match_pairs(path: Path):
    """Return [row, accelerating stock, decelerating stock, direction] with no daily reuse."""
    pairs = []
    for j, ok in enumerate(path.eligible):
        total, vol = path.total[j], path.vol[j]
        for sign in (1, -1):
            keep = ok & (np.sign(total) == sign)
            increasing = sign * path.change[j] > 0
            a, b = np.flatnonzero(keep & increasing), np.flatnonzero(keep & ~increasing)
            gap = np.abs(total[a, None] - total[b]) / .0025
            rms = np.abs(np.log(vol[a, None] / vol[b])) / np.log(1.2)
            left, right = np.nonzero((gap <= 1) & (rms <= 1))
            used = set()
            for i in np.argsort((gap + rms)[left, right], kind="stable"):
                f, s = a[left[i]], b[right[i]]
                if f not in used and s not in used:
                    pairs.append((j, f, s, sign))
                    used.update((f, s))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 4)


def ridge_probe(features, path: Path, train_rows, window, common):
    """Predict signed slope changes at all rows, with training-only feature normalization.

    Use [T,N,K] features on the same decision dates as path, a boolean [T]
    train mask and a [T,N] eligibility mask. Only evaluate held-out rows.
    """
    x = np.asarray(features)
    common = np.asarray(common, dtype=bool)
    train_rows = np.asarray(train_rows)
    if (train_rows.dtype != bool or train_rows.shape != x.shape[:1] or x.ndim != 3
            or x.shape[:2] != path.total.shape or common.shape != x.shape[:2]
            or not np.isfinite(x).all() or window < 2 or window % 2):
        raise ValueError("invalid probe dimensions, features, window or training mask")
    use = train_rows[:, None] & common & path.eligible
    if not use.any():
        raise ValueError("no eligible training data")
    y = path.change[use] * np.sqrt(window / 4) / path.vol[use].clip(1e-7)
    z = x[use].astype(np.float64)
    mu, sd = z.mean(0), z.std(0).clip(1e-7)
    z = (z - mu) / sd
    coef = np.linalg.solve(z.T @ z / len(y) + .001 * np.eye(z.shape[1]),
                           z.T @ (y - y.mean()) / len(y))
    return x @ (coef / sd) - mu @ (coef / sd) + y.mean()


def evaluate_pace(returns, live, valid, days, features, train_size):
    """Evaluate the three historical tests on one universe.

    Use an increasing array of training decision indices followed by contiguous
    held-out decision indices. features has shape [len(days), stocks, channels].
    Reports fractions and counts. The matched-pair test uses the full test roster.
    Ridge comparisons require eligibility at both t and t-5.
    """
    days = np.asarray(days, dtype=int)
    if not 0 < train_size < len(days) - 5 or np.any(np.diff(days[train_size:]) != 1):
        raise ValueError("need training history followed by at least six contiguous test dates")
    fit = np.arange(len(days)) < train_size
    common = np.asarray(valid, dtype=bool)[days - 5]
    paths, pred = {}, {}
    for h in (10, 20, 60):
        paths[h] = historical_path(returns, live, valid, days, h)
        pred[h] = ridge_probe(features, paths[h], fit, h, common)

    short, mid, long = (paths[h] for h in (10, 20, 60))
    mask = (short.eligible & long.eligible & common & ~fit[:, None]
            & (short.direction == long.direction) & (short.pace != long.pace))
    right = {h: np.sign(pred[h]) == np.sign(paths[h].change) for h in paths}

    def metric(ok, correct):
        n = int(ok.sum())
        return {"count": n, "accuracy": float(correct[ok].mean()) if n else None}

    joint = metric(mask, right[10] & right[60])
    ok = mid.eligible & common & ~fit[:, None]
    stable_direction = ok[5:] & ok[:-5]
    for lag in range(1, 6):
        earlier = slice(5 - lag, -lag)
        stable_direction &= (mid.direction[5:] == mid.direction[earlier])
        stable_direction &= common[earlier] & np.asarray(valid, bool)[days[earlier]]
    switched = stable_direction & (mid.pace[5:] != mid.pace[:-5])
    switches = metric(switched, right[20][5:] & right[20][:-5])
    pairs = match_pairs(Path(mid.total, mid.vol, mid.change, mid.eligible & ~fit[:, None]))
    j, a, b, sign = pairs.T
    x = (pred[20][j, a] - pred[20][j, b]) * sign
    matched = metric(common[j, a] & common[j, b], (x > 1e-11) + .5 * (np.abs(x) <= 1e-11))
    return {"matched": matched, "switch": switches, "conflict": joint}
