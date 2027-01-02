"""Public, NumPy-only reader for the within-market WaveletFusion study."""
from pathlib import Path
import csv

import numpy as np

ROOT = Path(__file__).resolve().parent
POOLS = {"A": "CSI300", "B": "CSI500", "C": "SP500"}


def pool_name(pool):
    key = POOLS.get(pool, pool)
    if key not in POOLS.values():
        raise ValueError("Use CSI300, CSI500 or SP500, or their A/B/C aliases.")
    return key


def daily_accounts(pool, table=1):
    """Daily net returns as decimals, in trade-date order."""
    key = pool_name(pool)
    if table not in (1, 2):
        raise ValueError("table must be 1 or 2")
    path = ROOT / "accounts" / f"Table{table}_daily_net.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["pool"] == key]
    return {col: np.asarray([r[col] for r in rows],
                            dtype=str if col in ("signal", "trade") else float)
            for col in rows[0] if col != "pool"}


def load(pool, model="WaveletFusion"):
    """Return aligned date x asset arrays. IDs are local to one universe.

    score is the pre-trading-rule score. Net returns are a daily series.
    For the WaveletFusion model, final_M2 is also available.
    """
    key = pool_name(pool)
    acc = daily_accounts(key)
    with np.load(ROOT / "panels" / f"{key}.npz", allow_pickle=False) as z:
        if model not in z["models"]:
            raise ValueError(f"Available models: {z['models'].tolist()}")
        data = {k: z[k] for k in ("signal", "trade", "asset", "valid")}
        for col in ("signal", "trade"):
            np.testing.assert_array_equal(data[col], acc[col])
        data["net"] = acc[model]
        fields = {"score": model, "future5": "future5", "future20": "future20"}
        if model == "WaveletFusion":
            fields["final_M2"] = "final_M2"
        for dest, src in fields.items():
            values = z[src]
            expanded = np.full(data["valid"].shape, np.nan, dtype=values.dtype)
            expanded[data["valid"]] = values
            data[dest] = expanded
    return data


if __name__ == "__main__":
    for pool in POOLS.values():
        panel = load(pool)
        print(pool, panel["score"].shape, panel["signal"][0], panel["trade"][-1])
