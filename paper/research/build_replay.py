"""Compile the CPU simulation mirror used by fusion/books.py."""
from pathlib import Path
import hashlib
import os
import subprocess

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "fusion"
    src = folder / "replay.cpp"
    store = Path(os.environ.get("FUSION_STORE", folder / "store")).resolve()
    store.mkdir(exist_ok=True, parents=True)
    suffix = ".dll" if os.name == "nt" else ".so"
    name = "sim_" + hashlib.sha256(src.read_bytes()).hexdigest()[:10] + suffix
    flags = ["-std=c++17", "-O3", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    dest = store / name
    subprocess.run([os.environ.get("CXX", "g++"), *flags, str(src), "-o", str(dest)], check=True)
    print(dest)
