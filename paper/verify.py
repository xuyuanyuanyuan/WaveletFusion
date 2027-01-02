"""Check the distributed files, dates, coverage and published annual returns."""
import csv
import hashlib
from pathlib import Path
import numpy as np

if __package__:
    from .read_scores import POOLS, ROOT, daily_accounts, load
else:
    from read_scores import POOLS, ROOT, daily_accounts, load


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    checks = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    paths = {f"panels/{p}.npz" for p in POOLS.values()} | {
        "accounts/Table1_daily_net.csv", "accounts/Table2_daily_net.csv",
        "accounts/annualized.csv"}
    for line in checks:
        digest, path = line.split("  ", 1)
        paths.remove(path)
        h = hashlib.sha256()
        with (ROOT / path).open("rb") as f:
            for part in iter(lambda: f.read(1048576), b""):
                h.update(part)
        require(h.hexdigest() == digest, f"Checksum mismatch: {path}")
    require(not paths, "Missing checksum")
    with (ROOT / "accounts/annualized.csv").open(encoding="utf-8") as f:
        target = {(int(r["table"]), r["pool"], r["model"]):
                  (int(r["days"]), float(r["net_annualized_pct"]))
                  for r in csv.DictReader(f)}
    require(len(target) == 81, "Unexpected table size")
    for name in POOLS.values():
        a, b = daily_accounts(name), daily_accounts(name, 2)
        d = load(name)
        for key in ("signal", "trade"):
            np.testing.assert_array_equal(a[key], b[key])
            dates = a[key].astype("datetime64[D]")
            require(np.all(dates[1:] > dates[:-1]), key)
        np.testing.assert_array_equal(a["trade"][:-1], a["signal"][1:])
        require(np.all(a["trade"] > a["signal"]), "Execution timing")
        np.testing.assert_allclose(a["WaveletFusion"], b["M2"], rtol=0, atol=1e-8)
        valid = d["valid"]
        n = int(valid.sum())
        require(valid.shape == (len(d["trade"]), len(np.unique(d["asset"]))), name)
        with np.load(ROOT / "panels" / f"{name}.npz", allow_pickle=False) as z:
            models = z["models"].tolist()
            require(len(models) == 20 and models == list(a)[2:], "Model list")
            require(set(z.files) == set(models) | {
                "signal", "trade", "asset", "valid", "models", "final_M2",
                "future5", "future20"}, "Panel schema")
            for model in models + ["final_M2"]:
                v = z[model]
                require(v.shape == (n,) and np.isfinite(v).all(), model)
        for h in (5, 20):
            mask = np.isfinite(d[f"future{h}"])
            require(not mask[~valid].any(), "Unexpected label outside valid mask")
            require(not mask[-h:].any() and mask[:-h].any(1).all(), f"Horizon {h}")
        for table, rec in [(1, a), (2, b)]:
            for col in list(rec)[2:]:
                r = rec[col]
                count, pct = target.pop((table, name, col))
                require(len(r) == count and np.isfinite(r).all(), col)
                ar = 100 * (np.prod(1 + r) ** (252 / count) - 1)
                require(abs(ar - pct) <= 0.005, f"{name} {col}: {ar} vs {pct}")
        print(f"{name}: {len(a['trade'])} days, {n} eligible observations, "
              "20 scores, 27 daily accounts OK")
    require(not target, "Unchecked accounts")
    print("Checksums, panels and all 81 annualized returns verified.")


if __name__ == "__main__":
    verify()
