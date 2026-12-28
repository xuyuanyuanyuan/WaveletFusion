"""A one-factor, long-only quadratic portfolio target with asymmetric costs."""

import numpy as np
from scipy.optimize import brentq


def daily_beta(returns, index_total, day):
    """Trailing 60-day single-index betas as of the close of day."""
    r = np.asarray(returns)
    index = np.asarray(index_total)
    if r.ndim != 2 or index.shape != (len(r),) or not 60 <= day < len(r):
        raise ValueError("supply aligned arrays and at least 60 prior closes")
    levels = index[day - 60:day + 1]
    if not np.isfinite(levels).all() or np.any(levels <= 0):
        raise ValueError("total return index must be positive and finite")
    changes = levels[1:] / levels[:-1] - 1.0
    changes -= changes.mean()
    beta = changes @ r[day - 59:day + 1] / max(changes @ changes, 1e-14)
    return beta.clip(-1.0, 3.0)


def target_weights(mu, beta, previous, target_beta, *, buy_cost=0.0015, sell_cost=0.0015):
    """Solve for pre-cost portfolio fractions on today's eligible names.

    Minimize 0.005 ||w||² + 0.0015 ||w-p||² + 0.009 (beta·w-target_beta)²
    plus asymmetric trading costs minus mu·w. Sum to one and bound each
    position between zero and max(2%, its previous weight). Use the
    *actual* prior holdings p divided by NAV. Funding and execution are
    deliberately separate from this target calculation.
    """
    mu, beta, previous = [np.asarray(a, dtype=float) for a in (mu, beta, previous)]
    if mu.ndim != 1 or mu.shape != beta.shape or mu.shape != previous.shape or not mu.size:
        raise ValueError("mu, beta and previous must be aligned nonempty vectors")
    if not all(np.isfinite(a).all() for a in (mu, beta, previous)):
        raise ValueError("inputs must be finite")
    if (previous < 0).any() or previous.sum() > 1 + 1e-9:
        raise ValueError("previous must be long-only weights without leverage")
    if not np.isfinite([buy_cost, sell_cost, target_beta]).all() or min(buy_cost, sell_cost) < 0:
        raise ValueError("provide nonnegative costs and a finite target beta")
    cap = np.maximum(0.02, previous)
    if cap.sum() < 1 - 1e-12:
        raise ValueError("the eligible universe cannot fill the budget at the position cap")
    if abs(cap.sum() - 1.0) <= 1e-12:
        return cap.copy()

    # Fix a beta multiplier, then solve for the budget multiplier. Each
    # coordinate has a no-trade interval around its previous weight.
    def project(multiplier):
        value = mu - 0.010 * previous - multiplier * beta
        buy, sell = value - buy_cost, value + sell_cost

        def weights(offset):
            move = np.maximum(buy - offset, 0) + np.minimum(sell - offset, 0)
            return np.clip(previous + move / 0.013, 0, cap)

        lo = np.min(buy - 0.013 * (cap - previous)) - 1e-6
        hi = np.max(sell + 0.013 * previous) + 1e-6
        offset = brentq(lambda z: weights(z).sum() - 1, lo, hi, xtol=1e-16)
        return weights(offset)

    def residual(multiplier):
        return multiplier - 0.018 * (beta @ project(multiplier) - target_beta)

    bound = 0.018 * (np.max(np.abs(beta)) + abs(target_beta)) + 1e-6
    return project(brentq(residual, -bound, bound, xtol=1e-16))
