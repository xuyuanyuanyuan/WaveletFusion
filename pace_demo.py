"""Compare five 16-dimensional descriptions of the same simulated return histories."""
import numpy as np
import torch

from demo import synthetic_panel
from wavelet_fusion import make_features
from wavelet_fusion.pace import evaluate_pace
from wavelet_fusion.portfolio import prefix


def controls(returns, days):
    """Past returns and unsmoothed two-block differences at the same t-5 endpoint."""
    r = returns.clip(-.3, .3)
    x, z = prefix(np.log1p(r)), prefix(r * r)
    end = np.asarray(days) - 4
    vol = np.sqrt(np.maximum((z[end] - z[end-120]) / 120, 0)).clip(.005, .1).astype('f4')
    widths = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, 100, 120, 180, 240])
    half = np.array([1, 2, 3, 4, 5, 7, 10, 13, 16, 21, 25, 30, 45, 60, 90, 120])
    e = end[:, None]
    trailing = (x[e] - x[e-widths]).transpose(0, 2, 1)
    diff = (x[e] - 2*x[e-half] + x[e-2*half]).transpose(0, 2, 1)
    return {
        "returns": (trailing / np.sqrt(widths) / vol[..., None]).astype('f4'),
        "two_block": np.arcsinh(diff.astype('f4') / np.sqrt(2*half).astype('f4') / vol[..., None]),
    }


def main():
    torch.set_num_threads(2)
    r, amount, live, valid, *_ = synthetic_panel(days=750, stocks=96)
    days = np.arange(360, len(r))
    x, _, _ = make_features(r, amount, live, valid, days[0], days[-1] + 1)
    bank = controls(r, days)
    bank["trend"] = x[:, 95:, :, 0].transpose(0, 1).numpy()
    bank["detail"] = x[:, 95:, :, 1].transpose(0, 1).numpy()
    bank["magnitude"] = np.abs(bank["detail"])
    print("Synthetic histories only. Each cell shows accuracy and sample count.")
    for name, features in bank.items():
        result = evaluate_pace(r, live, valid, days, features, train_size=210)
        print(name, " | ".join(f"{k} {v['accuracy']:.2%} ({v['count']})" if v['count']
                               else f"{k} (empty)" for k, v in result.items()))


if __name__ == "__main__":
    main()
