"""Fit one local model per seed and produce a single account's scoring inputs."""

from collections.abc import Sequence

import numpy as np
import torch

from .features import make_context, make_features
from .feedback import settled_feedback
from .model import WaveletGate, score
from .attention import TemporalGate
from .portfolio import allocate, correct_scores, market_switch, standardize


def fit(x, raw, y, mask, *, seed=17, epochs=4, batch_size=20, lr=0.005, variant="M1"):
    """Train one gate. The original M1 is the default. Use variant="M2" for time attention."""
    if min(epochs, batch_size) < 1 or lr <= 0:
        raise ValueError("epochs, batch_size and lr must be positive")
    y = torch.as_tensor(y, device=x.device, dtype=x.dtype)
    mask = torch.as_tensor(mask, device=x.device, dtype=torch.bool)
    if not mask.any() or not torch.isfinite(y[mask]).all():
        raise ValueError("need valid, finite training labels")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = WaveletGate() if variant == "M1" else TemporalGate(variant)
    model = model.to(device=x.device, dtype=x.dtype)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.002
    )
    n = x.size(0)
    for _ in range(epochs):
        batches = np.array_split(rng.permutation(n), (n + batch_size - 1) // batch_size)
        rng.shuffle(batches)
        for stocks in batches:
            i = torch.as_tensor(stocks, device=x.device)
            if not mask[i].any():
                continue
            optimizer.zero_grad(set_to_none=True)
            chunks = (i,) if variant == "M1" else i.split(10)
            n_valid = mask[i].sum()
            for j in chunks:
                loss = model.fit_loss(x[j], raw[j], y[j], mask[j])
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training loss")
                (loss * (mask[j].sum() / n_valid)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def predict(
    models: Sequence[WaveletGate], returns, amount, live, valid, index_total,
    industry, forward5, start, stop, *, return_weights=False, detail_readout="dynamic",
):
    """Score a single stock universe for decision days [start, stop).

    Pass daily arrays in chronological order. forward5 is the *decision-indexed*
    5-day open-to-open return panel. The settlement delay is applied internally.
    Keep start fixed across incremental calls so the market and feedback states
    have identical warmup histories. All outputs are NumPy arrays, time first.
    """
    if not models:
        raise ValueError("supply at least one trained model")
    device = models[0].order.device
    if any(m.order.device != device for m in models):
        raise ValueError("all models must use the same device")
    if not 440 <= start < stop <= len(returns):
        raise ValueError("need 340 observations for features and at least 100 for feedback")
    if np.shape(forward5) != np.shape(returns):
        raise ValueError("forward5 must have the same shape as returns")
    history = max(340, start - 220)
    x, raw, eligible = make_features(returns, amount, live, valid, history, stop, device=device)
    skip = start - history
    feedback = settled_feedback(x, eligible, forward5[history:stop])[skip:]
    mask = np.asarray(valid[start:stop], dtype=bool)
    totals = np.zeros(mask.shape, dtype=float)
    if return_weights:
        weights = np.zeros((*mask.shape, 2, 16), dtype=np.float64)
    for model in models:
        result = score(model, x[:, skip:], raw[:, skip:], eligible[:, skip:],
                       detail_readout=detail_readout)
        totals += result["score"].cpu().numpy().T
        if return_weights:
            weights += result["weights"].cpu().numpy().swapaxes(0, 1)
        del result
    stock = standardize(totals / len(models), mask)
    context = make_context(returns, amount, live, valid, index_total, industry, start, stop)
    combined = correct_scores(stock, feedback, context, mask)
    gate = market_switch(returns[:stop], valid[:stop], index_total[:stop], start)
    out = allocate(combined, gate)
    out.update(stock=stock, feedback=feedback, combined=combined, valid=mask)
    if return_weights:
        out["weights"] = np.where(mask[..., None, None], weights / len(models), 0.0)
    return out
