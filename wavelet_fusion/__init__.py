"""Dual-branch wavelet signals and long-only portfolio targets."""

from .features import (
    forward_returns_from_open, forward_returns_from_prices,
    make_context, make_features, make_targets,
)
from .feedback import settled_feedback
from .model import WaveletGate, score
from .attention import TemporalGate
from .optimizer import daily_beta, target_weights
from .pipeline import fit, predict
from .portfolio import allocate, correct_scores, market_switch

__all__ = [
    "WaveletGate", "TemporalGate", "score", "fit", "predict", "make_features", "make_targets",
    "forward_returns_from_open", "forward_returns_from_prices", "make_context",
    "settled_feedback", "correct_scores", "market_switch", "allocate",
    "daily_beta", "target_weights",
]
