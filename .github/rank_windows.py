"""Exercise the actual installed extension at a pair of overlapping blocks."""

from itertools import product

import numpy as np

import bottleneck as bn


def crossings():
    width = 512
    cases = list(product([-np.inf, 0.0, np.inf, np.nan], repeat=6))
    outputs = 0
    for dtype in (np.float32, np.float64):
        words = np.array(cases, dtype=dtype)
        # Three values exit as three others enter. The middle transition
        # also rebuilds the frequency tree at the next block boundary.
        data = np.full((len(words), 2 * width + 2), np.nan, dtype=dtype)
        data[:, width - 1 : width + 2] = words[:, :3]
        data[:, -3:] = words[:, 3:]
        for minimum in (1, 2, 3, 4):
            actual = bn.move_rank(data, width, min_count=minimum)[:, -3:]
            for j in range(3):
                visible = words[:, j + 1 : j + 4]
                current = visible[:, -1:]
                count = (~np.isnan(visible)).sum(axis=1)
                less = (visible < current).sum(axis=1)
                more = (visible > current).sum(axis=1)
                expected = (less - more) / np.maximum(1, count - 1)
                expected[np.isnan(current[:, 0]) | (count < minimum)] = np.nan
                np.testing.assert_array_equal(actual[:, j], expected)
                outputs += len(words)
    print("Exhaustive", len(words), "exit/entry patterns and", outputs, "outputs")


def extremes():
    """Use the slow Python implementation as a second, independent oracle."""
    for dtype in (np.int32, np.int64):
        bounds = np.iinfo(dtype)
        seed = [bounds.min, bounds.max, 0, bounds.min + 1, bounds.max - 1]
        values = np.resize(np.array(seed, dtype=dtype), (2, 3079, 2))
        # A backwards, non-unit stride with two outer axes.
        values = values[:, ::-1, :]
        result = bn.move_rank(values, window=1024, axis=1, min_count=1)
        oracle = bn.slow.move_rank(values, window=1024, axis=1, min_count=1)
        np.testing.assert_allclose(result, oracle, atol=1e-15, rtol=0)
    for dtype in (np.float32, np.float64):
        high = np.finfo(dtype).max
        tiny = np.finfo(dtype).smallest_subnormal
        seed = [-high, -tiny, -0.0, 0.0, tiny, high, np.nan]
        values = np.resize(np.array(seed, dtype=dtype), 4097)
        result = bn.move_rank(values, window=512, min_count=1)
        oracle = bn.slow.move_rank(values, window=512, min_count=1)
        np.testing.assert_allclose(result, oracle, atol=1e-7, rtol=0)
        constant = np.broadcast_to(np.array([tiny], dtype=dtype), (2, 4097))
        np.testing.assert_array_equal(bn.move_rank(constant, 512, min_count=1), 0)
    print("All extreme-value, signed-zero and non-unit-stride checks passed")


if __name__ == "__main__":
    crossings()
    extremes()
