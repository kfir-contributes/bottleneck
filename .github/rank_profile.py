"""Compare the parent and candidate native implementations in one process.

Both are checked against average ranks from pandas. Only rolling.rank() is
timed for pandas, including no normalization or calculation of counts.
"""

import importlib.util
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

import bottleneck as bn


def load_rank(directory):
    (library,) = (Path(directory) / "bottleneck").glob("move.*.so")
    spec = importlib.util.spec_from_file_location("original.move", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.move_rank is not bn.move_rank
    print("Comparison module", module.__file__)
    return module.move_rank


def measure(*calls, repetitions=6):
    for call in calls:
        call()
    samples = [[] for call in calls]
    for k in range(repetitions):
        for offset in range(len(calls)):
            i = (k + offset) % len(calls)
            start = perf_counter()
            calls[i]()
            samples[i].append((perf_counter() - start) * 1000)
    return [median(times) for times in samples]


def inputs(size):
    rng = np.random.default_rng(466)
    yield "random", rng.random(size)
    yield "ties", rng.integers(0, 64, size, dtype=np.int64)
    yield "sorted", np.arange(size, dtype=np.float64)
    values = rng.standard_normal(size).astype(np.float32)
    values[::5] = np.nan
    yield "missing", values


def differential(before):
    rng = np.random.default_rng(438)
    cases = cells = 0
    for width in (511, 512, 513, 1025, 2048):
        for length in (width, width + 127, width + 128, 4 * width + 3):
            for dtype in (np.int32, np.int64, np.float32, np.float64):
                values = rng.integers(-12, 13, size=(length, 3)).astype(dtype)
                if dtype == np.int64:
                    values[:, 0] += 2**55
                if np.issubdtype(dtype, np.floating):
                    values[::13, 0] = np.inf
                    values[::23, 0] = -np.inf
                    values[::3, 1] = np.nan
                    values[:, 2] = np.nan
                    values[-1, 2] = 0
                for data in (values, values[::-1], np.asfortranarray(values)):
                    for minimum in (1, width // 2, width):
                        kwargs = {"window": width, "min_count": minimum, "axis": 0}
                        expected = before(data, **kwargs)
                        actual = bn.move_rank(data, **kwargs)
                        np.testing.assert_array_equal(actual, expected, strict=True)
                        cases += 1
                        cells += expected.size
    print("Exactly matched the parent on", cases, "arrays and", cells, "outputs")


def default_minimum(before):
    print("default n window before_ms after_ms speedup")
    data = np.random.default_rng(466).random(32768)
    for width in (32, 512, 1024, 4096, 16384, 32768):
        previous = partial(before, data, width)
        candidate = partial(bn.move_rank, data, width)
        np.testing.assert_array_equal(previous(), candidate(), strict=True)
        old, new = measure(previous, candidate)
        print(
            "default", data.size, width, f"{old:.4f}", f"{new:.4f}", f"{old / new:.2f}x"
        )


def main():
    before = load_rank(sys.argv[1])
    print(
        "Bottleneck", bn.__version__, "NumPy", np.__version__, "pandas", pd.__version__
    )
    print("Candidate", sys.modules["bottleneck.move"].__file__)
    differential(before)
    default_minimum(before)
    print("input n window before_ms after_ms pandas_ms speedup")
    for label, data in inputs(32768):
        for width in (32, 128, 256, 512, 1024, 4096):
            minimum = width // 2
            rolling = pd.Series(data).rolling(width, min_periods=minimum)
            count = rolling.count().to_numpy()
            expected = 2 * ((rolling.rank().to_numpy() - 1) / (count - 1)) - 1
            original = partial(before, data, width, min_count=minimum)
            candidate = partial(bn.move_rank, data, width, min_count=minimum)
            result = candidate()
            np.testing.assert_array_equal(result, original(), strict=True)
            np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)
            old, new, pandas = measure(original, candidate, rolling.rank)
            print(
                label,
                data.size,
                width,
                f"{old:.3f}",
                f"{new:.3f}",
                f"{pandas:.3f}",
                f"{old / new:.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
