"""Local dual-branch wavelet memory for one stock universe.

Input axes are stock, observation date, scale and channel. Each observation
contains trend, signed detail, detail energy, trend/detail interaction and
activity change. The first 95 observations warm up the causal memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

BANDS = 16
MEM = 96


def torch_z(q: Tensor, valid: Tensor, clip: float | None = 3.0) -> Tensor:
    """Standardize per date across eligible stocks, then clip and standardize again."""
    if q.ndim not in (2, 3) or valid.shape != q.shape[:2]:
        raise ValueError("expected values [N,T] or [N,T,C] and eligibility [N,T]")
    mask = valid.bool()
    if q.ndim == 3:
        mask = mask.unsqueeze(-1)
    count = mask.sum(0).clamp_min(1)
    values = q.masked_fill(~mask, 0.0)
    centered = (values - values.sum(0) / count).masked_fill(~mask, 0.0)
    variance = centered.square().sum(0) / count
    standardized = centered / variance.clamp_min(1e-10).sqrt()
    if clip is None:
        return standardized
    return torch_z(standardized.clamp(-clip, clip), valid, None)


def _age_weights(alpha: Tensor) -> Tensor:
    """Normalized increments of j**alpha. Index zero is the latest observation."""
    j = torch.arange(MEM + 1, dtype=alpha.dtype, device=alpha.device)
    # Avoid evaluating log(0) in the gradient with respect to alpha.
    power = torch.where(j == 0, 0.0, torch.exp(j.clamp_min(1).log() * alpha))
    return (power[1:] - power[:-1]) / power[-1]


def _energy_memory(energy: Tensor, alpha: Tensor) -> Tensor:
    """Smooth each group's energy over 96 observations with the same learned age law."""
    kernel = _age_weights(alpha).flip(0)
    n = energy.shape[1] - MEM + 1
    # Use the same window matrix as the original readout. Bound its size for long panels.
    block = min(n, 512)
    matrix = F.pad(kernel, (block - 1, block - 1)).unfold(0, block + MEM - 1, 1).flip(0)
    series = energy.transpose(1, -1).contiguous()
    windows = []
    for start in range(0, n, block):
        length = min(block, n - start)
        data = series[..., start : start + length + MEM - 1]
        windows.append(data.flatten(0, -2) @ matrix[:length, :data.size(-1)].T)
    return torch.cat(windows, dim=-1).view(*series.shape[:-1], n).transpose(1, -1)


class WaveletGate(nn.Module):
    """One local encoder shared by the trend and detail heads, without cross-scale attention."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("center", torch.linspace(-1.0, 1.0, BANDS))
        self.order = nn.Parameter(torch.tensor(-0.15))
        self.global_logits = nn.Parameter(torch.zeros(2, BANDS))
        self.encoder = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 12))
        # Reserved slots preserve checkpoint compatibility and initialization order.
        # Neither cross nor mix is used in the local computation.
        self.cross = nn.Linear(12, 36, bias=False).requires_grad_(False)
        self.read = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 2, bias=False))
        self.aux = nn.Linear(12, 1)
        self.mix = nn.Parameter(torch.zeros(2), requires_grad=False)
        self.response = nn.Linear(4, 2)
        with torch.no_grad():
            self.response.weight.zero_()
            self.response.weight[:, :2] = 0.015
            self.response.bias.zero_()

    @classmethod
    def from_npz(cls, path: str | Path, **kwargs) -> WaveletGate:
        """Load a local gate state dictionary saved as numeric NPZ arrays."""
        model = cls(**kwargs)
        with np.load(path, allow_pickle=False) as arrays:
            model.load_state_dict({key: torch.from_numpy(arrays[key]) for key in arrays.files})
        return model.eval()

    def alpha(self) -> Tensor:
        """Return the learned memory order between 0.5 and 1."""
        return 0.5 + 0.5 * self.order.sigmoid()

    def model_input(self, x: Tensor) -> Tensor:
        return x

    def energy_prior(self, x: Tensor) -> Tensor:
        return _energy_memory(x[..., 2], self.alpha())

    def pooled(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 4 or x.shape[2:] != (BANDS, 5) or x.size(1) < MEM:
            raise ValueError("expected x [N,T+95,16,5] with T >= 1")
        scale = self.center.expand_as(x[..., 0])
        hidden = self.encoder(torch.cat((x, scale.unsqueeze(-1)), dim=-1))
        now = hidden[:, MEM - 1 :]

        # Each stock, scale and hidden unit has its own causal time series.
        u = hidden.permute(0, 2, 3, 1).contiguous()
        kernel = _age_weights(self.alpha()).flip(0)
        smooth = F.conv1d(u.flatten(0, 2).unsqueeze(1), kernel[None, None])
        memory = smooth.view(*u.shape[:3], -1).permute(0, 3, 1, 2)
        logits = self.read(torch.cat((now, memory), dim=-1)).transpose(-2, -1)
        p = (logits + self.global_logits).softmax(dim=-1)
        risk = self.aux((p.mean(2).unsqueeze(-1) * now).sum(2)).squeeze(-1)
        return p, risk

    def forward(self, x: Tensor, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Training features, gate probabilities and auxiliary risk prediction."""
        if raw.shape != (*x.shape[:2], 3):
            raise ValueError("expected raw [N,T+95,3]")
        p, risk = self.pooled(x)
        current = self.model_input(x)[:, MEM - 1 :]
        trend = (p[:, :, 0] * current[..., 0]).sum(-1)
        detail = (p[:, :, 1] * current[..., 1]).sum(-1)
        vol = raw[:, MEM - 1 :, 2] / 0.02
        return torch.stack((trend * vol, detail), dim=-1), p, risk

    def fit_loss(self, x: Tensor, raw: Tensor, y: Tensor, mask: Tensor) -> Tensor:
        """Fit 5/20-day relative returns and 5-day risk on fully observed labels.

        y has shape [N,T,3]. mask [N,T] must exclude any unsettled targets.
        """
        features, p, risk = self(x, raw)
        if mask.shape != risk.shape or y.shape != (*risk.shape, 3):
            raise ValueError("expected targets [N,T,3] and mask [N,T]")
        y = y.masked_fill(~mask.bool().unsqueeze(-1), 0.0)
        a, d = features.unbind(-1)
        pred = self.response(torch.stack((a, d, a * d, (a - d).abs()), dim=-1))
        loss = (pred - y[..., :2]).square().mean(-1)
        loss = loss + 0.020 * (risk - y[..., 2]).square()
        # A small KL penalty discourages concentrating the entire mass on one group.
        kl = (p * (p.clamp_min(1e-9) * BANDS).log()).sum(-1)
        kl = self.active_heads(kl).mean(-1)
        return ((loss + 0.002 * kl) * mask).sum() / mask.sum().clamp_min(1.0)

    def active_heads(self, x: Tensor) -> Tensor:
        return x


@torch.no_grad()
def score(model: WaveletGate, x: Tensor, raw: Tensor, valid: Tensor, *,
          detail_readout: str | int = "dynamic") -> dict[str, Tensor]:
    """Compute the deployed stock signal before feedback and background controls.

    Supply the entire universe together. The neural pass is batched by stock,
    while normalization uses all eligible stocks at each date. Returned trend,
    detail and score are [N,T], and weights are [N,T,2,16] in that branch order.
    Weights are meaningful only where valid is true. For a frozen-model
    intervention, replace just the final detail readout with "off", "equal",
    "flip", "magnitude" or a zero-based band index. Internal computations remain unchanged.
    """
    if x.ndim != 4 or x.size(0) == 0 or raw.shape != (*x.shape[:2], 3):
        raise ValueError("expected x [N,T+95,16,5] and raw [N,T+95,3]")
    if valid.shape != (x.size(0), x.size(1) - MEM + 1):
        raise ValueError("expected eligibility [N,T]")
    p = torch.cat([model.pooled(batch)[0] for batch in x.split(24)], dim=0)
    log_p = p.clamp_min(1e-12).log()
    prior = model.global_logits
    correction = (log_p - log_p.mean(-1, keepdim=True)) - (prior - prior.mean(-1, keepdim=True))
    energy = model.energy_prior(x)
    logits = 2.0 * energy.unsqueeze(2) + 0.5 * correction
    weights = logits.softmax(dim=-1)

    current = model.model_input(x)[:, MEM - 1 :]
    if type(detail_readout) is int and 0 <= detail_readout < BANDS:
        weights[:, :, 1] = 0
        weights[:, :, 1, detail_readout] = 1
    elif detail_readout == "equal":
        weights[:, :, 1] = 1 / BANDS
    elif detail_readout not in ("dynamic", "off", "flip", "magnitude"):
        raise ValueError("expected dynamic, off, equal, flip, magnitude or a band index in [0, 15]")
    trend = (weights[:, :, 0] * current[..., 0]).sum(-1) * raw[:, MEM - 1 :, 2] / 0.02
    values = current[..., 1]
    if detail_readout == "magnitude":
        values = values.abs()
    detail = (weights[:, :, 1] * values).sum(-1)
    branches = torch_z(torch.stack((trend, detail), dim=-1), valid)
    if detail_readout == "off":
        branches[..., 1] = 0
    elif detail_readout == "flip":
        branches[..., 1].neg_()
    # The final sum uses the account's float64, unclipped population z-score.
    total = branches.double().sum(-1)
    count = valid.bool().sum(0).clamp_min(1)
    centered = (total - total.sum(0) / count).masked_fill(~valid.bool(), 0.0)
    std = (centered.square().sum(0) / count).sqrt().clamp_min(1e-12)
    return {
        "score": centered / std,
        "trend": branches[..., 0],
        "detail": branches[..., 1],
        "weights": weights,
    }
