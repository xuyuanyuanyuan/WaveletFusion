"""Delayed cross-sectional feedback on price and activity interaction channels."""

import numpy as np
import torch
from scipy.signal import lfilter
from scipy.stats import rankdata

from .model import MEM, torch_z
from .portfolio import standardize


@torch.no_grad()
def settled_feedback(x: torch.Tensor, valid: torch.Tensor, forward5: np.ndarray) -> np.ndarray:
    """Build a [T,N] feedback score from a contiguous series of T signal days.

    x includes the extra 95 warmup observations. valid is [N,T].
    forward5[t] is the return between opens t+1 and t+6, indexed by
    the *decision* day. Its value first enters the state on day t+6.
    Supply up to 220 extra signal days at the beginning, then discard
    their outputs. Carry this state across evaluation dates.
    """
    if x.ndim != 4 or x.shape[-2:] != (16, 5) or x.shape[1] < MEM:
        raise ValueError("expected features [N,T+95,16,5]")
    n, t = x.size(0), x.size(1) - MEM + 1
    forward5 = np.asarray(forward5, dtype=float)
    if valid.shape != (n, t) or forward5.shape != (t, n):
        raise ValueError("expected validity [N,T] and decision-indexed returns [T,N]")
    mask = valid.detach().cpu().numpy().T.astype(bool)
    settled = mask & np.isfinite(forward5)
    # Even if the caller supplies eventual outcomes, the trailing six dates
    # have no settled targets within this panel.
    settled[-6:] = False
    ranks = rankdata(np.where(settled, forward5, np.nan), axis=1, nan_policy="omit")
    y = standardize(ranks, settled)
    count = settled.sum(axis=1, keepdims=True)
    current = x[:, MEM - 1:]

    def channel(raw):
        features = torch_z(raw, valid).transpose(0, 1).contiguous().cpu().numpy()
        alignment = np.einsum("tnb,tn->tb", features, y, optimize=True)
        history = np.zeros_like(alignment)
        usable = np.where(count >= 60, alignment / count.clip(1), 0.0)
        history[6:] = usable[:-6]
        rate = 2.0 / 43
        state = lfilter([rate], [1.0, rate - 1.0], history, axis=0)
        state /= np.sqrt(np.mean(state ** 2, axis=1, keepdims=True) + 1e-6)
        z = np.einsum("tnb,tb->tn", features, state.clip(0), optimize=True)
        return standardize(z, mask, 3.0)

    price = channel(current[..., 3])
    activity = channel(current[..., 0] * current[..., 4].tanh())
    return standardize(0.25 * price + 0.75 * activity, mask)
