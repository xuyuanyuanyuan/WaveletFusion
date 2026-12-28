"""Causal Haar features, same-market controls and settlement-aware targets."""

import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import rankdata

from .portfolio import prefix, rolling_mean, standardize


def basis():
    """A normalized 16-by-120 bank with overlapping Gaussian windows in log scale."""
    widths = np.log(np.arange(1.0, 121.0))
    centers = np.linspace(0.0, np.log(120.0), 16)
    return softmax(-0.5 * ((widths[None] - centers[:, None]) / 0.33) ** 2, axis=1)


def _activity(amount, live):
    # Forward-fill only. Leading missing observations have log activity zero.
    ok = (amount > 1) & np.isfinite(amount) & live
    z = np.where(ok, np.log(np.maximum(amount, 1.0)), np.nan)
    for j in range(1, len(z)):
        z[j] = np.where(np.isfinite(z[j]), z[j], z[j - 1])
    return np.nan_to_num(z)


def _check(r, valid, start, stop, minimum, *panels):
    if np.ndim(r) != 2 or not minimum <= start < stop <= len(r):
        raise ValueError(f"need a [days,stocks] return panel with {minimum} prior days")
    if any(np.shape(a) != r.shape for a in (valid, *panels)):
        raise ValueError("all stock panels must be aligned")
    if not np.isfinite(r[:stop]).all():
        raise ValueError("provide finite simple returns and a separate eligibility mask")


def make_features(returns, amount, live, valid, start, stop, device="cpu"):
    """Return features [N,T+95,16,5], raw [N,T+95,3] and eligibility [N,T].

    A decision at t uses two adjacent windows ending at t-5 for all
    half-widths 1..120. Include the first 95 endpoints for memory warmup.
    """
    _check(returns, valid, start, stop, 339, amount, live)
    r = returns[:stop].clip(-0.3, 0.3)
    sigma = np.sqrt(rolling_mean(r ** 2, 120)).clip(0.005, 0.10)
    prices = prefix(np.log1p(r))
    activity = prefix(_activity(amount[:stop], live[:stop]))
    first = start - 95
    end = torch.arange(first, stop, device=device)[:, None] + 1 - 5
    d = torch.arange(1, 121, device=device)[None]
    scale = (2.0 * d).sqrt()
    bank = torch.as_tensor(basis().T.copy(), dtype=torch.float32, device=device)
    tokens, raw = [], []
    for i in range(0, r.shape[1], 48):
        cols = slice(i, i + 48)
        c = torch.as_tensor(prices[:, cols].T.copy(), device=device)
        a = torch.as_tensor(activity[:, cols].T.copy(), device=device)
        vol = torch.as_tensor(sigma[first - 5:stop - 5, cols].T.copy(),
                              dtype=torch.float32, device=device)
        last, middle, old = c[:, end], c[:, end - d], c[:, end - 2 * d]
        trend = torch.asinh((last - old).float() / scale / vol[..., None])
        detail = torch.asinh((last - 2 * middle + old).float() / scale / vol[..., None])
        change = ((a[:, end] - 2 * a[:, end - d] + a[:, end - 2 * d]).float() / d).clamp(-4, 4)
        channels = (trend, detail, torch.log1p(detail.square()), trend * detail.tanh(), change)
        tokens.append(torch.stack([u @ bank for u in channels], dim=-1))
        raw.append(torch.stack((trend.mean(-1) * vol, detail.mean(-1), vol), dim=-1))
    mask = torch.as_tensor(valid[start:stop].T.copy(), dtype=torch.bool, device=device)
    return torch.cat(tokens), torch.cat(raw), mask


def _controls(returns, valid, index_total, industry, start, stop, live):
    if np.shape(index_total) != (len(returns),) or not (index_total[:stop] > 0).all():
        raise ValueError("expected one positive index level per day")
    index = index_total[:stop]
    market = np.r_[0.0, index[1:] / index[:-1] - 1.0]
    r = returns[:stop].clip(-0.3, 0.3)
    use = valid[start:stop]

    def z(x):
        return standardize(x, use, 3.0)

    def sensitivity(window, downside):
        if downside:
            mask = (market[:, None] < 0) & live[:stop]
            count = rolling_mean(mask, window).clip(0.02)
            mean = rolling_mean(market[:, None] * mask, window)
            cov = rolling_mean(r * market[:, None] * mask, window)
            cov -= rolling_mean(r * mask, window) * mean / count
            var = rolling_mean(market[:, None] ** 2 * mask, window) - mean ** 2 / count
        else:
            mean = rolling_mean(market, window)
            cov = rolling_mean(r * market[:, None], window) - rolling_mean(r, window) * mean[:, None]
            var = (rolling_mean(market ** 2, window) - mean ** 2)[:, None]
        return z(cov[start:] / var[start:].clip(1e-8))

    long_beta = sensitivity(240, False)
    peers = np.zeros_like(long_beta)
    for j, tags in enumerate(industry[start:stop]):
        known = use[j] & (tags >= 0)
        if known.sum() <= 2:
            continue
        _, group = np.unique(tags[known], return_inverse=True)
        a = long_beta[j, known]
        # Leave out the stock itself and shrink peer means toward zero.
        peers[j, known] = (np.bincount(group, weights=a)[group] - a) / (np.bincount(group)[group] + 4)
    return dict(
        peer=z(peers), defence=sensitivity(120, True), long_down=sensitivity(240, True),
        beta=sensitivity(60, False),
        vol=z(np.log(np.sqrt(rolling_mean(r ** 2, 120)[start:]).clip(0.005, 0.10))),
    )


def make_context(returns, amount, live, valid, index_total, industry, start, stop):
    """Point-in-time lagged momentum, activity, downside and peer controls."""
    _check(returns, valid, start, stop, 239, amount, live, industry)
    factors = _controls(returns, valid, index_total, industry, start, stop, live)
    use = valid[start:stop]
    activity = _activity(amount[:stop], live[:stop])
    cumulative = prefix(np.log1p(returns[:stop].clip(-0.3, 0.3)))
    days = np.arange(start, stop)
    return dict(
        rawlag=standardize(cumulative[days - 4] - cumulative[days - 24], use, 3.0),
        act=standardize(rolling_mean(activity, 240)[start:], use, 3.0),
        **{k: factors[k] for k in ("peer", "defence", "long_down")},
    )


def forward_returns_from_open(open_returns, horizon):
    """Input row i measures open i to open i+1. Output row i enters at i+1."""
    if horizon < 1 or np.ndim(open_returns) != 2:
        raise ValueError("expected a positive horizon and [days,stocks] open returns")
    n = len(open_returns) - horizon - 1
    y = np.full(open_returns.shape, np.nan)
    if n > 0:
        wealth = np.ones((n, open_returns.shape[1]))
        for j in range(1, horizon + 1):
            wealth *= 1 + open_returns[j:j + n]
        y[:n] = wealth - 1
    return y


def forward_returns_from_prices(intraday, overnight, cashadj, live, valid, horizon):
    """Decision-indexed label with dividends held in cash until the exit open.

    intraday and overnight are gross multipliers. cashadj is a cash distribution
    per unit of preceding close value. Entry and exit must both be observable.
    """
    if horizon < 1 or any(a.shape != live.shape for a in (intraday, overnight, cashadj, valid)):
        raise ValueError("supply aligned panels and a positive horizon")
    n = len(live) - horizon - 1
    y = np.full(live.shape, np.nan, dtype=np.float32)
    if n <= 0:
        return y
    value = intraday[1:n + 1].copy()
    cash = np.zeros_like(value)
    for j in range(1, horizon + 1):
        day = slice(j + 1, n + j + 1)
        cash += value * cashadj[day]
        value *= overnight[day]
        if j < horizon:
            value *= intraday[day]
    ok = valid[:n] & live[1:n + 1] & live[horizon + 1:]
    y[:n] = np.where(ok, value + cash - 1, np.nan)
    return y


def make_targets(returns, valid, index_total, industry, open_returns, start, stop, *,
                 live=None, forward_returns=None, cutoff=None):
    """Residualized cross-sectional ranks for 5 and 20 days, plus 5-day risk.

    Labels are [N,T,3], mask [N,T]. cutoff is the last observed open index
    (inclusive). Provide decision-indexed arrays in forward_returns[5] and
    forward_returns[20] to use a cash-dividend convention.
    """
    if live is None:
        live = np.ones_like(valid, dtype=bool)
    _check(returns, valid, start, stop, 239, live, industry, open_returns)
    cutoff = len(returns) - 1 if cutoff is None else cutoff
    if not 0 <= cutoff < len(returns):
        raise ValueError("invalid settlement cutoff")
    factors = _controls(returns, valid, index_total, industry, start, stop, live)
    use = valid[start:stop]
    sector = standardize(factors["defence"] + factors["peer"], use)
    controls = np.stack((sector, factors["beta"], factors["vol"]), axis=-1)
    days = np.arange(start, stop)
    active = use.copy()
    targets = []
    for h in (5, 20):
        fwd = (forward_returns_from_open(open_returns, h) if forward_returns is None
               else forward_returns[h])
        if fwd.shape != returns.shape:
            raise ValueError("forward return panels must be aligned by decision day")
        label = fwd[start:stop]
        ok = use & np.isfinite(label) & ((days + h + 1 <= cutoff)[:, None])
        active &= ok
        ranks = rankdata(np.where(ok, label, np.nan), axis=1, nan_policy="omit")
        u = standardize(ranks, ok)
        for j, row in enumerate(ok):
            if row.sum() >= 64:
                mat = controls[j, row]
                mat -= mat.mean(0)
                coef = np.linalg.solve(mat.T @ mat + 1e-6 * np.eye(3), mat.T @ u[j, row])
                u[j, row] -= mat @ coef
        targets.append(standardize(u, ok))
    variance = np.zeros(use.shape)
    for j in range(1, 6):
        entry = np.minimum(days + j, len(returns) - 1)
        exit_day = np.minimum(entry + 1, len(returns) - 1)
        r = open_returns[entry]
        active &= live[entry] & live[exit_day] & np.isfinite(r)
        variance += np.where(active, r, 0.0) ** 2 / 5.0
    targets.append(standardize(np.log(1e-6 + variance), active, 3.0))
    return np.stack(targets, axis=-1).transpose(1, 0, 2), active.T
