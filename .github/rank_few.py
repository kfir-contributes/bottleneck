"""Compare the installed extension with the prior block algorithm.

Pass the prior wheel directory and the 128-endpoint trial directory.
Use --audit for an instrumented copy, excluded from all timings.
"""
import argparse
from functools import partial
from itertools import product
from pathlib import Path
import sys

import numpy as np


def overlap(width, eligible, dtype, hole, order="ties"):
    """One stretch of good endpoints starting at the first output of block two."""
    data = np.full(3 * width + 1, np.nan, dtype=dtype)[::-1]
    run = data[width + 1 : 2 * width + eligible]
    if order == "ties":
        run[:] = np.arange(run.size) % 7
        run[::31] = np.inf
        run[::37] = -np.inf
    elif order == "equal":
        run[:] = -0.0
    elif order == "sorted":
        run[:] = np.arange(run.size)
    else:
        run[:] = np.random.default_rng(466).standard_normal(run.size)
    if hole:
        run[width // 2] = np.nan
    return data, width - int(hole)


def exact_score(window):
    """Locate both ends of the last value's tie group in a sorted copy."""
    values = np.sort(window[~np.isnan(window)])
    if len(values) == 1:
        return 0.0
    lo = np.searchsorted(values, window[-1], side="left")
    hi = np.searchsorted(values, window[-1], side="right")
    return (int(lo + hi) - len(values)) / (len(values) - 1)


def boundaries(previous, current, eligible):
    cases = exact = positions = 0
    for width, dtype, n, hole in product(
        (512, 513, 1025, 4096), (np.float32, np.float64), (0, 1, 2, 7, 31, 32, 33, 64, 127, 128, 129, 130), (0, 1)
    ):
        data, minimum = overlap(width, n, dtype, hole)
        ends = np.flatnonzero(eligible(data, width, minimum))
        np.testing.assert_array_equal(ends, np.arange(2 * width, 2 * width + n))
        actual = current(data, width, min_count=minimum)
        old = previous(data, width, min_count=minimum)
        np.testing.assert_array_equal(old, actual, strict=True)
        np.testing.assert_array_equal(np.flatnonzero(~np.isnan(actual)), ends)
        expected = [exact_score(data[i - width + 1 : i + 1]) for i in ends]
        np.testing.assert_allclose(actual[ends], expected, rtol=0, atol=np.finfo(dtype).eps)
        cases += 1
        positions += data.size
        exact += len(ends)
    print("Overlap:", cases, "inputs,", positions, "outputs,", exact, "sorted-rank comparisons")
    assert cases == 192 and exact == 10944


def appended(previous, current, eligible):
    # Start with a gap that is about to expire. Appending one observation
    # changes the number of eligible outputs in this block from 32 to 33.
    comparisons = 0
    for width, dtype, order in product(
        (512, 1024, 4096), (np.float32, np.float64), ("ties", "sorted", "random", "equal")
    ):
        array, minimum = overlap(width, 33, dtype, 1, order)
        stop = 2 * width + 33
        a = array[:stop]
        x = current(a[:-1], width, min_count=minimum)
        y = current(a, width, min_count=minimum)
        assert eligible(a, width, minimum).sum() == 33
        np.testing.assert_array_equal(x, y[:-1], strict=True)
        np.testing.assert_array_equal(y, previous(a, width, min_count=minimum), strict=True)
        comparisons += 1
    print("Append at the cutoff:", comparisons, "unchanged prefixes")
    assert comparisons == 24


def blocks(previous, current):
    rng = np.random.default_rng(1414)
    cases = sparse = elements = 0
    for width, dtype, density, layout in product(
        (512, 997, 2048), (np.float32, np.float64), (0, 0.001, 0.025, 0.5, 0.99, 1), (0, 1, 2)
    ):
        values = rng.integers(-11, 12, size=(3, 6 * width + 19)).astype(dtype)
        values[:, ::101] = np.inf
        values[:, 1::83] = -np.inf
        values[:, 2::5] = -0.0
        values[rng.random(values.shape) >= density] = np.nan
        data, axis = [(values, 1), (values.T, 0), (values[::-1, ::-2], 1)][layout]
        middle = int(width * density)
        for minimum in sorted({1, width, max(1, middle), min(width, middle + 1)}):
            options = dict(window=width, min_count=minimum, axis=axis)
            x = previous(data, **options)
            y = current(data, **options)
            np.testing.assert_array_equal(x, y, strict=True)
            cases += 1
            elements += x.size
            sparse += 0 < np.count_nonzero(~np.isnan(x)) <= 32
    assert sparse
    print("Strides and gaps:", cases, "arrays,", elements, "matching outputs")


def timings(previous, trial, current, eligible, timed):
    print("name length window minimum outputs prior_ms trial_ms revised_ms")
    for order, width, n in product(
        ("random", "ties", "sorted", "equal"), (512, 1025, 4096, 8191, 32768),
        (1, 8, 16, 24, 31, 32, 33, 48, 64, 127, 128, 129),
    ):
        a, minimum = overlap(width, n, np.float64, 0, order)
        assert eligible(a, width, minimum).sum() == n
        calls = [partial(f, a, width, min_count=minimum) for f in (previous, trial, current)]
        baseline = calls[0]()
        for call in calls[1:]:
            np.testing.assert_array_equal(baseline, call(), strict=True)
        print(order, a.size, width, minimum, n, *(f"{v:.6f}" for v in timed(calls)))

    width = 4096
    base = np.random.default_rng(466).random(32768)
    for gap in (0, 1, 4096, 4097, 4104, 4127, 4128, 4129, 4160, 4224, 4225, 8192, 2, 100):
        a = base.copy()
        minimum = width
        if gap == 100:
            a[:] = np.nan
            a[::gap] = base[::gap]
            minimum = 1
        elif gap:
            a[::gap] = np.nan
            if gap == 2:
                minimum //= 2
        n = int(eligible(a, width, minimum).sum())
        calls = [partial(f, a, width, min_count=minimum) for f in (previous, trial, current)]
        baseline = calls[0]()
        for call in calls[1:]:
            np.testing.assert_array_equal(baseline, call(), strict=True)
        print(f"step_{gap}", len(a), width, minimum, n, *(f"{v:.6f}" for v in timed(calls)))


def trace(directory, load_native):
    instrumented = load_native(directory, "traced")
    for n in (0, 1, 7, 31, 32, 33, 128, 129):
        a, minimum = overlap(512, n, np.float64, 0)
        instrumented(a, 512, min_count=minimum)
    gaps = np.arange(32768, dtype=np.float64)
    gaps[::4097] = np.nan
    instrumented(gaps, 4096)


def audit(directory):
    # Collect stderr from the instrumented copy. This process only times
    # the normal release builds, which have no additional I/O.
    import subprocess

    cmd = [sys.executable, "-IB", __file__, str(directory), "--trace"]
    output = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=40)
    lines = [s for s in output.stderr.splitlines() if s.startswith("rank:")]
    expected = []
    for n in (0, 1, 7, 31, 32, 33, 128, 129):
        expected.append("rank: scan 0")
        expected.append(f"rank: scan {n}" if n <= 32 else "rank: sort")
    # An initial block and six overlapping ones each have one full window.
    print("Dispatch:", lines)
    assert lines[:len(expected)] == expected, lines
    rest = lines[len(expected):]
    assert rest == ["rank: scan 1"] * 7, rest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior", type=Path)
    cli.add_argument("--trial", type=Path)
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--trace", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run with assertions enabled")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rank_limits import eligible, load_native, timed

    if args.trace:
        trace(args.prior, load_native)
        return
    import bottleneck as bn

    previous = load_native(args.prior, "previous")
    if args.trial is None:
        cli.error("--trial is required for comparing the two scan limits")
    trial = load_native(args.trial, "longer")
    assert previous is not bn.move_rank and trial not in (previous, bn.move_rank)
    if args.audit:
        audit(args.audit)
    boundaries(previous, bn.move_rank, eligible)
    appended(previous, bn.move_rank, eligible)
    blocks(previous, bn.move_rank)
    timings(previous, trial, bn.move_rank, eligible, timed)


if __name__ == "__main__":
    main()
