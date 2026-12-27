"""Check the bounded bootstrap against a full draw-by-origin-by-endpoint array."""
import numpy as np
import pytest

from examples.research.delay.paired import summarize


def test_same_origins_in_every_endpoint_and_correct_family_tails():
    # The full reference spans several batches in the implementation.
    x = np.arange(67) - 25
    effects = {"gain": x, "loss": -x, "step": (x > 0).astype(float)}
    draws, seed = 8941, 104
    result = summarize(effects, seed, draws)
    assert result == summarize(effects, seed, draws)
    assert [r["name"] for r in result] == list(effects)
    d = np.column_stack(list(effects.values()))
    indices = np.random.default_rng(seed).integers(0, len(x), (draws, len(x)))
    samples = d[indices].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975, .025 / 3, 1 - .025 / 3], axis=0)
    for j, row in enumerate(result):
        assert row["n"] == len(x)
        assert row["mean"] == d[:, j].mean()
        limits = [row[k] for k in ("lower95", "upper95", "lower_family", "upper_family")]
        assert limits == pytest.approx(bounds[:, j])
        assert row["positive"] == int(bounds[2, j] > 0)
    assert [result[0][key] for key in ("wins", "ties", "losses")] == [41, 1, 25]
    assert result[1]["positive"] == 0
    assert result[2]["positive"] == 1


def test_all_extinct_starts_count_and_tie():
    assert summarize({"extinct": [0.0] * 8}) == [
        dict(name="extinct", n=8, mean=0, lower95=0, upper95=0,
             lower_family=0, upper_family=0, wins=0, ties=8, losses=0, positive=0)
    ]


def test_one_contrast_has_no_family_penalty():
    result, = summarize({"single": [0, -4, 1, 2, 1]}, draws=101)
    assert result["lower_family"] == result["lower95"]
    assert result["upper_family"] == result["upper95"]


@pytest.mark.parametrize("effects", [
    {}, {"a": []}, {"a": [1], "b": [0, 1]}, {"a": [[1]]}, {"a": 5},
    {"a": [np.inf]}, {"a": [1, -np.inf]}, {"a": [np.nan]},
])
def test_bad_inputs(effects):
    with pytest.raises(ValueError):
        summarize(effects)


@pytest.mark.parametrize("draws", [0, -1, 1.5, True])
def test_bad_draw_count(draws):
    with pytest.raises(ValueError, match="draws"):
        summarize({"valid": [1, 2, 3]}, draws=draws)
