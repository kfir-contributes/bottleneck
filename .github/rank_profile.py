"""Time rolling ranks on identical data with and without ties.

The pandas reference is checked after normalizing its one-based average ranks
to the interval [-1, 1]. The pandas timer covers rank only, not normalization.
"""

from functools import partial
from statistics import median
from timeit import repeat

import numpy as np
import pandas as pd

import bottleneck as bn


def elapsed(call):
    call()
    return median(repeat(call, number=1, repeat=3)) * 1000


def inputs(size):
    rng = np.random.default_rng(466)
    yield "random", rng.random(size)
    yield "ties", rng.integers(0, 64, size, dtype=np.int64)
    yield "sorted", np.arange(size, dtype=np.float64)
    values = rng.standard_normal(size).astype(np.float32)
    values[::5] = np.nan
    yield "missing", values


def main():
    print(
        "Bottleneck", bn.__version__, "NumPy", np.__version__, "pandas", pd.__version__
    )
    print("C function", bn.move_rank)
    print("input n window native_ms pandas_ms")
    for label, data in inputs(32768):
        for width in (32, 128, 256, 512, 1024, 4096):
            minimum = width // 2
            rolling = pd.Series(data).rolling(width, min_periods=minimum)
            count = rolling.count().to_numpy()
            expected = 2 * ((rolling.rank().to_numpy() - 1) / (count - 1)) - 1
            result = bn.move_rank(data, width, min_count=minimum)
            np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)
            native = elapsed(partial(bn.move_rank, data, width, min_count=minimum))
            pandas = elapsed(rolling.rank)
            print(label, data.size, width, f"{native:.3f}", f"{pandas:.3f}", flush=True)


if __name__ == "__main__":
    main()
