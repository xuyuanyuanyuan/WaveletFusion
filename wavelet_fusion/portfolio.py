"""Within-market score corrections and inputs to a long-only optimizer.

Each row is a signal date. The market switch can use that day's close.
Orders based on these signals are eligible from the following open.
"""

from collections.abc import Mapping

import numpy as np


def prefix(x: np.ndarray) -> np.ndarray:
    """Cumulative sum over dates, with a leading zero for half-open slices."""
    x = np.asarray(x)
    return np.concatenate(
        (np.zeros((1,) + x.shape[1:], dtype=np.float64),
         np.cumsum(x, axis=0, dtype=np.float64))
    )


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean including the current observation, with expanding warmup."""
    if window < 1:
        raise ValueError("window must be positive")
    c = prefix(x)
    end = np.arange(1, len(c))
    start = np.maximum(0, end - window)
    count = (end - start).reshape((-1,) + (1,) * (c.ndim - 1))
    return (c[1:] - c[start]) / count


def standardize(x: np.ndarray, valid: np.ndarray, clip: float | None = None) -> np.ndarray:
    """Daily cross-sectional z-score. Invalid entries and constant rows become zero.

    Arrays start with [days, stocks] and can have a third feature axis.
    If clipping is requested, standardize again after clipping the z-scores.
    """
    x = np.asarray(x)
    valid = np.asarray(valid, dtype=bool)
    if x.ndim not in (2, 3) or valid.shape != x.shape[:2]:
        raise ValueError("expected [days, stocks, ...] and a [days, stocks] mask")
    mask = valid if x.ndim == 2 else valid[..., None]
    n = mask.sum(1, keepdims=True).clip(1)
    mean = np.where(mask, x, 0.0).sum(1, keepdims=True) / n
    diff = np.where(mask, x - mean, 0.0)
    std = np.sqrt((diff * diff).sum(1, keepdims=True) / n)
    z = diff / std.clip(1e-12)
    if clip is None:
        return z
    if clip <= 0:
        raise ValueError("clip must be positive")
    return standardize(z.clip(-clip, clip), valid)


def _strength(series: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Average the normalized Haar approximation across 120 half-window widths."""
    c = prefix(np.log1p(series.clip(-0.4, 0.4)))
    scale = np.sqrt(rolling_mean(series * series, 120)[dates].clip(1e-9))
    end = dates + 1
    bands = []
    for width in range(1, 121):
        recent = c[end] - c[end - width]
        earlier = c[end - width] - c[end - 2 * width]
        trend = (recent + earlier) / np.sqrt(2.0 * width)
        bands.append(np.arcsinh(trend / scale))
    return np.mean(bands, axis=0)


def market_switch(
    returns: np.ndarray, valid: np.ndarray, index_total: np.ndarray, start: int
) -> np.ndarray:
    """Return a 0/1 state for every date from signal index start to the end.

    Supply aligned finite daily simple returns and a membership mask, both
    [days, stocks], and a positive benchmark total-return index [days].
    Keep start fixed as the history grows. The state uses 120 warmup dates
    before start, with 240 observations required at the first warmup date.
    """
    r = np.asarray(returns).clip(-0.3, 0.3)
    valid = np.asarray(valid, dtype=bool)
    index = np.asarray(index_total)
    if r.ndim != 2 or valid.shape != r.shape or index.shape != (len(r),):
        raise ValueError("misaligned return panel, membership mask or index")
    if not 359 <= start < len(r):
        raise ValueError("start must be a signal index with at least 359 earlier dates")
    if not np.isfinite(r).all() or not np.isfinite(index).all() or (index <= 0).any():
        raise ValueError("expected finite returns and a positive finite index")

    benchmark = np.r_[0.0, index[1:] / index[:-1] - 1.0]
    count = valid.sum(1).clip(1)
    equal = np.where(valid, r, 0.0).sum(1) / count
    mean = rolling_mean(benchmark, 240)
    variance = rolling_mean(benchmark ** 2, 240) - mean * mean
    covariance = rolling_mean(r * benchmark[:, None], 240) - rolling_mean(r, 240) * mean[:, None]
    beta = covariance / variance[:, None].clip(1e-8)
    # Yesterday's beta exposure weights today's realized returns.
    exposure = standardize(beta, valid, 3.0)
    style = np.r_[0.0, (exposure[:-1] * r[1:]).sum(1) / count[:-1]]

    dates = np.arange(start - 120, len(r))
    breadth = _strength(equal, dates)
    market = _strength(benchmark, dates)
    balance = breadth - np.maximum(market - breadth, 0.0)
    signal = np.minimum(balance, _strength(style, dates))
    # Hysteresis preserves the previous state inside the neutral band.
    state = float(signal[0] >= 0)
    gate = np.empty_like(signal)
    for i, value in enumerate(signal):
        if value > 0.30:
            state = 1.0
        elif value < -0.30:
            state = 0.0
        gate[i] = state
    return gate[120:]


def correct_scores(
    stock: np.ndarray,
    feedback: np.ndarray,
    context: Mapping[str, np.ndarray],
    valid: np.ndarray,
) -> np.ndarray:
    """Apply settled feedback, lagged momentum, risk and trading activity.

    All inputs use the same [signal days, stocks] layout. Combine the stock
    scores from the fitted seeds before calling this function. Feedback must
    use only outcomes already settled by each signal date.
    """
    stock = np.asarray(stock)
    feedback = np.asarray(feedback)
    fields = ("rawlag", "defence", "long_down", "peer", "act")
    if feedback.shape != stock.shape or any(np.shape(context[k]) != stock.shape for k in fields):
        raise ValueError("score, feedback and context arrays must have the same shape")
    core = standardize(0.75 * stock - 0.25 * feedback, valid)
    trend = standardize(core + 0.25 * context["rawlag"], valid)
    risk = standardize(
        context["defence"] + 0.5 * context["long_down"] + 1.5 * context["peer"], valid
    )
    return standardize(trend + risk + 0.25 * context["act"], valid)


def allocate(scores: np.ndarray, gate: np.ndarray) -> dict[str, np.ndarray]:
    """Produce signed rankings, a soft beta target and expected-return inputs.

    State 0 reverses the ranking and lowers the target beta to zero. Portfolio
    weights still require a long-only optimizer with trading constraints.
    """
    scores = np.asarray(scores)
    gate = np.asarray(gate, dtype=np.float64)
    if scores.ndim != 2 or gate.shape != (len(scores),) or not np.isin(gate, [0, 1]).all():
        raise ValueError("expected a binary market state per score row")
    signed = scores * (2.0 * gate - 1.0)[:, None]
    return {"scores": signed, "target_beta": gate.copy(), "mu": signed * (12 * 1e-4)}
