"""A tiny offline training and prediction example using synthetic inputs only."""

import numpy as np
import torch

from wavelet_fusion import (
    daily_beta, fit, forward_returns_from_open, make_features, make_targets,
    predict, target_weights,
)
from wavelet_fusion.pace import effective_half_width


def synthetic_panel(seed=17, days=600, stocks=72):
    rng = np.random.default_rng(seed)
    index_returns = rng.normal(0.0002, 0.009, days)
    index_total = 100 * np.cumprod(1 + index_returns)
    loading = rng.uniform(0.4, 1.6, stocks)
    overnight = rng.normal(0.0, 0.005, (days, stocks))
    intraday = index_returns[:, None] * loading + rng.normal(0.0, 0.012, (days, stocks))
    returns = (1 + overnight) * (1 + intraday) - 1
    open_returns = np.full_like(returns, np.nan)
    open_returns[:-1] = (1 + intraday[:-1]) * (1 + overnight[1:]) - 1
    amount = rng.lognormal(15, 0.55, returns.shape)
    live = np.ones_like(returns, dtype=bool)
    valid = rng.random(returns.shape) > 0.025
    industry = np.broadcast_to(np.arange(stocks) % 8, returns.shape)
    return returns, amount, live, valid, index_total, industry, open_returns


def main():
    torch.set_num_threads(2)
    returns, amount, live, valid, index, industry, open_returns = synthetic_panel()
    first, start, stop = 475, 580, len(returns)
    # The final training decision is start-22. Its 20-day outcome settles
    # at start-1, before the first evaluation close.
    end = start - 21
    x, raw, _ = make_features(returns, amount, live, valid, first, end)
    y, mask = make_targets(
        returns, valid, index, industry, open_returns, first, end,
        live=live, cutoff=start - 1,
    )
    models = [fit(x, raw, y, mask, seed=s, epochs=1, variant="M2") for s in (17, 29, 43)]
    with torch.no_grad():
        print("M2 temporal attention:", tuple(models[0].time_weights(x[:1, -96:]).shape))
    result = predict(
        models, returns, amount, live, valid, index, industry,
        forward_returns_from_open(open_returns, 5), start, stop, return_weights=True,
    )
    # One target from a cash account. Only eligible names reach the optimizer.
    use = valid[-1]
    beta = daily_beta(returns, index, stop - 1)[use]
    w = target_weights(result["mu"][-1, use], beta, np.zeros_like(beta), result["target_beta"][-1])
    print("Synthetic example | signal days x stocks:", result["scores"].shape)
    print("Memory orders:", [round(m.alpha().item(), 5) for m in models])
    print("Trend/detail weights:", result["weights"].shape)
    half = effective_half_width(result["weights"], result["valid"])
    print("Median trend/detail half-widths on last day:", np.nanmedian(half[-1], axis=0).round(2))
    print(f"Last close: {use.sum()} eligible, {(w > 1e-9).sum()} targets, sum={w.sum():.8f}")


if __name__ == "__main__":
    main()
