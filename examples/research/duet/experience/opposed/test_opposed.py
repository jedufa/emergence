"""Small algebra and provenance checks. No source or recipient simulations."""
from itertools import product

import pytest

if __package__:
    from . import observe
else:
    import observe


def test_strict_bound_and_reversed_code():
    for b in (-3, -1, 1, 3):
        for row in product((-1, 0, 1), repeat=3):
            values = [0]*36
            values[0], values[3] = -b, b
            values[6:9] = row
            values[15+5*3] = 1 if b > 0 else -1
            flags = observe.describe(values, 0)
            assert {"opposed", "direct", "contrast", "gain"} <= flags
            checks = (b*d*(b*d + sum(x*y for x,y in zip(row,h))) > 0
                      for h in product((-1,0,1), repeat=3) for d in (-1,1))
            assert ("exact_gain" in flags) == all(checks)
            assert ("no_feedback" in flags) == (row == (0,0,0))
            assert ("exact_negative" in flags) == ("exact" in flags and b < 0)


def test_equal_outputs_cancel_and_wrong_magnitudes_fail():
    values = [0]*36
    values[2], values[5] = 2, -2
    values[17], values[32] = 3, 3
    flags = observe.describe(values, 2)
    assert "exact_direct" in flags and "contrast" not in flags
    values[32] = 4
    assert "exact_loss" in observe.describe(values, 2)
    values[5] = -1
    assert not observe.describe(values, 2)
    assert not observe.describe(values, 1)


def test_diploid_sums_repeated_sampling_and_zero_donor():
    key = observe.keys(True)[0]
    rows = [[*key[:2], j+1, 0, 0, *([0]*72)] for j in range(256)]
    assert observe.census(key, 0, rows)["opposed"] == 0
    for row in rows:
        row[3:5] = [11, 2]
        row[5+1], row[5+36+4] = -1, 1
        row[5+31] = 1
    result = observe.census(key, 15, rows)
    assert result["sampled_donors"] == 1
    assert result["exact_gain"] == result["units_exact_gain"] == 256
    rows[-1][5+31] = 0
    with pytest.raises(ValueError, match="conflicting"):
        observe.census(key, 15, rows)
    rows[-1][3] = 42
    rows[-1][4] = 0
    with pytest.raises(ValueError, match="disagrees"):
        observe.census(key, 15, rows)
