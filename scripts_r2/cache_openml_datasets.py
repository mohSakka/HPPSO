"""Sequentially cache all 14 OpenML + sklearn datasets required for EXP-11/EXP-12."""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import time

from hppso.experiments.train_neural_network import DATASETS, OPENML, load_partitions


def main() -> None:
    t0 = time.perf_counter()
    for i, name in enumerate(DATASETS, start=1):
        ts = time.perf_counter()
        parts, scaler, _ = load_partitions(name, sample_cap=2000)
        x_tr, y_tr = parts["train"]
        x_va, y_va = parts["validation"]
        x_te, y_te = parts["test"]
        src = f"OpenML:{OPENML[name]}" if name in OPENML else "sklearn"
        print(
            f"[{i:02d}/{len(DATASETS)}] {name:18s} ({src:13s}) "
            f"tr={x_tr.shape}, va={x_va.shape}, te={x_te.shape}, y={y_tr.shape[1]} "
            f"({time.perf_counter() - ts:.2f}s)",
            flush=True,
        )
    print(f"All {len(DATASETS)} datasets verified/cached in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
