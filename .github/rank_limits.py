"""Find where the block algorithm pays off, including its short-run cutoff.

Compare installed extensions in the same Python process. The caller supplies
the original scan, the first block implementation and the version with
the eligibility check. The current installation also fixes wide counts.
"""

import importlib.util
import sys
from fractions import Fraction
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def load_native(directory, label):
    (library,) = (Path(directory) / "bottleneck").glob("move.*.so")
    spec = importlib.util.spec_from_file_location(f"{label}.move", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(label, library)
    return module.move_rank


def qualifies(indices, width, minimum, skip):
    end = len(indices)
    while end >= minimum and indices[end - 1] - indices[end - minimum] >= width:
        end -= 1
    return end >= minimum and indices[end - 1] >= skip


def rule_tests():
    cases = accepted = skipped_prefix = needs_search = 0
    for width in range(1, 8):
        for length in range(width, 2 * width + 1):
            for mask in product((0, 1), repeat=length):
                indices = [i for i, bit in enumerate(mask) if bit]
                valid = [
                    sum(mask[max(0, i - width + 1) : i + 1]) if bit else 0
                    for i, bit in enumerate(mask)
                ]
                for minimum in range(1, width + 1):
                    # First block prelude and a subsequent block's overlap.
                    for skip in sorted({minimum - 1, width - 1}):
                        expected = max(valid[skip:], default=0) >= minimum
                        actual = qualifies(indices, width, minimum, skip)
                        assert expected == actual, (width, mask, minimum, skip)
                        cases += 1
                        accepted += expected
                        skipped_prefix += (
                            not expected and max(valid, default=0) >= minimum
                        )
                        needs_search += expected and valid[indices[-1]] < minimum
    print(
        "Qualification cases",
        cases,
        "with eligible outputs",
        accepted,
        "overlap-only matches",
        skipped_prefix,
        "earlier matches",
        needs_search,
    )
    assert skipped_prefix > 0 and needs_search > 0


def eligible(a, window, minimum):
    """Direct cumulative count, independent of the rank and block code."""
    present = ~np.isnan(a)
    counts = present.cumsum()
    counts[window:] -= counts[:-window].copy()
    return present & (counts >= minimum)


def timed(calls):
    """Rotate order and run fast calls repeatedly to reduce timer noise."""
    times = [[] for _ in calls]
    loops = []
    for call in calls:
        start = perf_counter()
        call()
        loops.append(max(1, min(300, int(0.003 / max(perf_counter() - start, 1e-9)))))
    for repeat in range(6):
        for j in range(len(calls)):
            i = (j + repeat) % len(calls)
            start = perf_counter()
            for _ in range(loops[i]):
                calls[i]()
            times[i].append((perf_counter() - start) * 1000 / loops[i])
    return [median(row) for row in times]


def workloads():
    rng = np.random.default_rng(466)
    width = 4096
    length = 32768
    random = rng.random(length)
    yield "dense", random, width, width
    yield "all_missing", np.full(length, np.nan), width, width
    for step in (width, width + 1, 2, 100):
        a = random.copy()
        if step == 100:
            a[:] = np.nan
            a[::step] = random[::step]
            yield "1pct_valid", a, width, 1
            yield "1pct_full", a, width, width
        else:
            a[::step] = np.nan
            if step == 2:
                yield "half_min", a, width, width // 2
                yield "half_plus_one", a, width, width // 2 + 1
            else:
                yield f"gap_{step}", a, width, width
    # The default minimum gives one possible result at n == window.
    # n == window + 128 is the first length where block sorting can run.
    for width, extra in product((512, 4096, 65536), (0, 127, 128, 512)):
        yield f"tail_{extra}", rng.random(width + extra), width, width
    for extra in (127, 128, 512):
        a = rng.integers(0, 64, size=4096 + extra, dtype=np.int64)
        yield f"ties_{extra}", a, 4096, 4096


def check_native(funcs):
    print("workload n window min_count eligible scan_ms blocks_ms checked_ms")
    for name, a, width, minimum in workloads():
        expected = eligible(a, width, minimum)
        calls = [partial(f, a, width, min_count=minimum) for f in funcs]
        reference = calls[0]()
        np.testing.assert_array_equal(~np.isnan(reference), expected)
        for call in calls[1:]:
            np.testing.assert_array_equal(call(), reference, strict=True)
        results = timed(calls)
        print(
            name,
            a.size,
            width,
            minimum,
            expected.sum(),
            *(f"{value:.6f}" for value in results),
            flush=True,
        )


def wide_float32(original, revision):
    """A large counter can lose a unit in float32. Use an integer oracle."""
    width = 2**23 + 1
    data = np.zeros(width + 128, dtype=np.float32)
    data[width - 1] = 1
    # The first complete window has (width - 1) observations below 1.
    # Later zeroes have one higher value, and all other comparisons are ties.
    expected = np.full(129, -1 / (width - 1), dtype=np.float32)
    expected[0] = 1
    before = original(data, width)[-129:]
    after = revision(data, width)[-129:]
    print(
        "float32 width",
        width,
        "expected, original, revision",
        *(float(a[0]) for a in (expected, before, after)),
    )
    np.testing.assert_array_equal(after, expected, strict=True)


def average_ranks(width, tail, gap):
    """Count the leading zeroes analytically, then rank only the small tail."""
    result = np.full_like(tail, np.nan)
    for i, x in enumerate(tail):
        # With the default minimum any missing observation disqualifies
        # the output. The optional leading gap expires after one step.
        if (gap and i == 0) or np.isnan(tail[: i + 1]).any():
            continue
        zeros = width - 1 - i
        first = np.count_nonzero(tail[:i] < x) + (zeros if x > 0 else 0)
        ties = np.count_nonzero(tail[:i] == x) + (zeros if x == 0 else 0)
        last = first + ties
        average = Fraction(first + last, 2)
        result[i] = float(2 * average / (width - 1) - 1)
    return result


def precision_checks(original, previous, revised):
    """Appending values cannot change the ranks of a shared prefix."""
    rng = np.random.default_rng(466)
    for width, gap, start in (
        (2**23 + 2, False, [1, 1, 0, -1]),
        (2**24 + 1, True, [0, 1, -1, 0]),
        (2**24 + 2, False, [0, 1, -1, 0]),
    ):
        data = np.zeros(width + 128, dtype=np.float32)
        if gap:
            data[0] = np.nan
        tail = data[width - 1 :]
        tail[:] = rng.integers(-4, 5, size=tail.size)
        tail[:4] = start
        tail[[23, 57, 126]] = [-np.inf, np.inf, np.nan]
        expected = average_ranks(width, tail, gap)

        # Four possible outputs select the scan. Appending 125 values
        # reaches the block threshold but leaves those windows unchanged.
        short = data[: width + 3]
        parent = original(short, width)[-4:].copy()
        scan = previous(short, width)[-4:].copy()
        blocks = previous(data, width)[-129:].copy()
        fixed_scan = revised(short, width)[-4:].copy()
        fixed_blocks = revised(data, width)[-129:].copy()
        print(
            "precision width",
            width,
            "gap",
            gap,
            "parent",
            parent.tolist(),
            "previous blocks",
            blocks[:4].tolist(),
            "revised",
            fixed_blocks[:4].tolist(),
            flush=True,
        )
        np.testing.assert_array_equal(scan, parent, strict=True)
        assert not np.array_equal(scan, blocks[:4], equal_nan=True)
        np.testing.assert_array_equal(fixed_scan, expected[:4], strict=True)
        np.testing.assert_array_equal(fixed_blocks, expected, strict=True)
        if width == 2**23 + 2:
            assert parent[0] > 1 and blocks[1] != expected[1]
        elif gap:
            assert np.isfinite(parent[0]) and np.isnan(expected[0])
        else:
            assert np.isnan(parent[0]) and blocks[0] != 0 and expected[0] == 0
    print("Verified 387 block and 12 scan outputs against exact average ranks.")


def main():
    import bottleneck as bn

    parent = load_native(sys.argv[1], "scan")
    prior = load_native(sys.argv[2], "blocks")
    previous = load_native(sys.argv[3], "previous")
    assert len({parent, prior, previous, bn.move_rank}) == 4
    print("revision", sys.modules["bottleneck.move"].__file__)
    rule_tests()
    check_native((parent, prior, bn.move_rank))
    wide_float32(parent, bn.move_rank)
    precision_checks(parent, previous, bn.move_rank)


if __name__ == "__main__":
    main()
