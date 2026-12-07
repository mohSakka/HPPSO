"""Sequentially cache all 14 OpenML + sklearn datasets with socket timeouts, retries, and smallest-first ordering."""

from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

from pathlib import Path
import socket
import time

from sklearn import datasets

from hppso.experiments.train_neural_network import DATASETS, OPENML, load_partitions

# Order smallest/fastest first so heavy downloads don't block light datasets
SMALLEST_FIRST = (
    "california_housing",
    "diabetes",
    "linnerud",
    "wine",
    "breast_cancer",
    "digits",
    "ionosphere",
    "qsar_biodeg",
    "semeion",
    "mfeat_factors",
    "spambase",
    "cpu_act",
    "elevators",
    "pol",
    "ailerons",
    "yprop",
    "texture",
    "satimage",
    "mtp",
    "superconduct",
)


def _clean_zero_byte_cache_files() -> None:
    root = Path(datasets.get_data_home())
    for folder in (root, root.with_name(f"{root.name}_recovery")):
        if not folder.exists():
            continue
        for pat in ("*.arff.gz", "*.gz", "*.tmp"):
            for p in folder.rglob(pat):
                try:
                    if p.is_file() and p.stat().st_size == 0:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass


def main() -> None:
    socket.setdefaulttimeout(120)
    t0 = time.perf_counter()
    failures: list[tuple[str, str]] = []

    for i, name in enumerate(SMALLEST_FIRST, start=1):
        src = f"OpenML:{OPENML[name]}" if name in OPENML else "sklearn"
        ok = False
        last_err = ""
        for attempt in range(1, 4):
            _clean_zero_byte_cache_files()
            ts = time.perf_counter()
            try:
                parts, _, _ = load_partitions(name, sample_cap=2000)
                x_tr, y_tr = parts["train"]
                x_va, _ = parts["validation"]
                x_te, _ = parts["test"]
                print(
                    f"[{i:02d}/{len(SMALLEST_FIRST)}] {name:18s} ({src:13s}) "
                    f"tr={x_tr.shape}, va={x_va.shape}, te={x_te.shape}, y={y_tr.shape[1]} "
                    f"(try {attempt}, {time.perf_counter() - ts:.2f}s)",
                    flush=True,
                )
                ok = True
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                print(
                    f"[{i:02d}/{len(SMALLEST_FIRST)}] WARN {name} attempt {attempt}/3 failed: {last_err}",
                    flush=True,
                )
                time.sleep(2.0 * attempt)
        if not ok:
            failures.append((name, last_err))

    print(
        f"Dataset pre-cache finished in {time.perf_counter() - t0:.1f}s "
        f"({len(SMALLEST_FIRST) - len(failures)}/{len(SMALLEST_FIRST)} ready)",
        flush=True,
    )
    if failures:
        print("FAILED DATASETS:", failures, flush=True)


if __name__ == "__main__":
    main()
