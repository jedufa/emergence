import pytest
from examples.research.duet.experience.independent import signals


def test_rank_ties_and_direction():
    for score,expected in [([1,1,1],.5),([0,1,2],0),([2,1,0],1),([2,2,0],.75)]:
        assert signals.concordance(score,[1,0,0])==expected
    with pytest.raises(ValueError):
        signals.concordance([1,2],[0,0])


def test_count_later_successes_lost_at_half():
    source={"alive":[4]*96,"births":[0]*96,"breeders":[0]*96,"fraction":[2,3,3]+[0]*93}
    early={"alive":[0,1]+[0]*94}
    final={"alive":[1,1]+[0]*94}
    r=next(signals.record("test",[source]*24,early,final,"fraction"))
    assert r["majorities"]==2
    assert r["true_positive"]==r["false_positive"]==r["missed"]==1
    assert r["failed_early_but_succeeded"]==1


def test_original_reader_identity():
    from examples.research.duet.experience.independent import viewer
    with pytest.raises(ValueError):
        viewer.histories(b"partial file")
