"""M2. Each branch queries 20 observations of the other branch at the same stock."""
import math

import torch
from torch import Tensor, nn

from .model import BANDS, MEM, WaveletGate, _energy_memory

LOOKBACK = 20


class TimeCross(nn.Module):
    """Single-query cross-attention. There is one distribution over dates per endpoint."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(BANDS, 8, bias=False)
        self.k = nn.Linear(BANDS, 8, bias=False)
        self.v = nn.Linear(BANDS, BANDS, bias=False)

    def forward(self, x: Tensor, history: Tensor, *, uniform=False):
        # x and history start 19 dates before the first output endpoint.
        v = self.v(history).unfold(1, LOOKBACK, 1).transpose(-1, -2)
        if uniform:
            return v.mean(-2), v.new_full(v.shape[:-1], 1 / LOOKBACK)
        query = self.q(x[:, LOOKBACK - 1:])
        keys = self.k(history).unfold(1, LOOKBACK, 1)
        p = ((query.unsqueeze(-2) @ keys) / math.sqrt(query.size(-1))).softmax(-1)
        return (p @ v).squeeze(-2), p.squeeze(-2)


class TemporalGate(WaveletGate):
    """M2 and matched controls. Use the same variant at fit and checkpoint load."""

    variants = ("M2", "M2mean", "M2self", "no_A", "no_D", "no_mem", "no_energy",
                "no_DtoA", "no_AtoD", "no_I", "no_Q")

    def __init__(self, variant="M2"):
        super().__init__()
        if variant not in self.variants:
            raise ValueError(f"unknown TemporalGate variant {variant!r}")
        self.variant = variant
        self.a_from_d = TimeCross()
        self.d_from_a = TimeCross()
        self.use_ad = variant not in ("no_A", "no_D", "no_DtoA")
        self.use_da = variant not in ("no_A", "no_D", "no_AtoD")
        if not self.use_ad:
            self.a_from_d.requires_grad_(False)
        if not self.use_da:
            self.d_from_a.requires_grad_(False)
        if variant == "M2mean":
            for path in (self.a_from_d, self.d_from_a):
                path.q.requires_grad_(False)
                path.k.requires_grad_(False)
        if variant == "no_mem":
            self.order.requires_grad_(False)

    def model_input(self, x):
        v = self.variant
        if v not in ("no_A", "no_D", "no_energy", "no_I", "no_Q"):
            return x
        return x * x.new_tensor([v != "no_A", v != "no_D", v not in ("no_D", "no_energy"),
                                v not in ("no_A", "no_D", "no_I"), v != "no_Q"])

    def active_heads(self, x):
        if self.variant == "no_A":
            return x[..., 1:]
        if self.variant == "no_D":
            return x[..., :1]
        return x

    def _memory(self, values):
        if self.variant == "no_mem":
            return values[:, MEM - 1:]
        return _energy_memory(values, self.alpha())

    def energy_prior(self, x):
        if self.variant in ("no_D", "no_energy"):
            return torch.zeros_like(x[:, MEM - 1:, :, 2])
        return self._memory(x[..., 2])

    def _attention(self, x):
        a, d = x[:, MEM - LOOKBACK:, :, :2].unbind(-1)
        use_self = self.variant == "M2self"
        uniform = self.variant == "M2mean"
        out, weights = [], []
        for on, module, q, other in [(self.use_ad, self.a_from_d, a, d),
                                      (self.use_da, self.d_from_a, d, a)]:
            if on:
                y, w = module(q, q if use_self else other, uniform=uniform)
            else:
                y = torch.zeros_like(q[:, LOOKBACK - 1:])
                w = y.new_zeros(*y.shape[:2], LOOKBACK)
            out.append(y)
            weights.append(w)
        return torch.stack(out, 2), torch.stack(weights, 2)

    def time_weights(self, x: Tensor) -> Tensor:
        """[stock, output date, branch, 20] from oldest to newest. Disabled paths return zeros."""
        self._check(x)
        return self._attention(self.model_input(x))[1]

    @staticmethod
    def _check(x):
        if x.ndim != 4 or x.shape[2:] != (BANDS, 5) or x.size(1) < MEM:
            raise ValueError("expected x [N,T+95,16,5] with T >= 1")

    def pooled(self, x: Tensor):
        self._check(x)
        x = self.model_input(x)
        scale = self.center.expand_as(x[..., 0])
        h = self.encoder(torch.cat((x, scale.unsqueeze(-1)), -1))
        now = h[:, MEM - 1:]
        base = self.read(torch.cat((now, self._memory(h)), -1)).transpose(-2, -1)
        update, _ = self._attention(x)
        p = (base + self.global_logits + update).softmax(-1)
        weights = self.active_heads(p.transpose(-2, -1)).mean(-1)
        risk = self.aux((weights.unsqueeze(-1) * now).sum(2)).squeeze(-1)
        return p, risk
