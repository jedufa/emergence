"""Synthetic accounting checks for the retrospective first-parent audit."""
import pytest

from examples.research.duet.experience.parity.retrospective import Earnings


def receipt(net):
    # Seven successful gathers for a total of 11+net, one spoiled loss of 3,
    # and eight non-rest actions. The ninth tick is a first payment.
    return [999, 300, 309, 9, 7, 1, 11+net, 3, 8, 0, net+8, net, net+15]


def test_payment_boundaries_and_weighting():
    pooled = Earnings()
    for gains in ((1, 14, 15, 29, 30), (31,)):
        group = Earnings()
        for gain in gains:
            group.add(receipt(gain))
        n = len(gains)
        group.close([n, n, 0, n, n-1, 512])
        pooled.combine(group)
    x = pooled.summary()
    assert x["first"] == 6 and x["net_median"] == 22
    assert (x["net_one"], x["net_ge15"], x["net_ge30"]) == (1, 4, 2)
    assert x["signed_food_ge30"] == 3 and x["age_median"] == 9


@pytest.mark.parametrize("column", [2, 3, 6, 7, 8, 9, 10, 11, 12])
def test_bad_energy_or_age(column):
    row = receipt(15)
    row[column] += 1
    with pytest.raises(ValueError):
        Earnings().add(row)


def test_parent_event_balance():
    group = Earnings()
    group.add(receipt(15))
    with pytest.raises(ValueError):
        group.close([1, 1, 1, 1, 0, 512])
    with pytest.raises(ValueError):
        group.close([1, 0, 0, 2, 0, 512])
