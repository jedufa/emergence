"""Historical replay, inheritance and one single-score perturbation."""
import pytest
from examples.research.duet.experience.spark import spark as s


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return s.build(tmp_path_factory.mktemp("spark"))


def test_reproduction_and_policy_descent(exe,tmp_path):
    raw,rows=s.invoke(exe,tmp_path,3,(0,-1,-1,0),s.WATCH)
    low,_=s.invoke(exe,None,1,(-1,16,-1,0))
    s.historical(raw+low,None)
    with pytest.raises(ValueError):
        s.historical(raw+low+b" ",None)
    family,transmission=s.ancestry(tmp_path,rows)
    assert len(family)==16468
    assert [(family[i]["a"],family[i]["b"],family[i]["born"])
            for i in (318,347,362,374,376)]==[
        (231,232,58),(203,234,90),(318,347,286),(232,362,304),(362,374,316)]
    assert [family[i]["paid_from"] for i in (318,347,362)]==[341,102,84]
    last={x["uid"]:x for x in transmission if x["tick"]==7200}
    assert [i for i in sorted(last) if i<=256 and last[i]["living"]]==list(s.FOUR)
    assert (last[203]["gather"],last[203]["clean_gather"])==(1024,426)
    assert (last[231]["rest"],last[231]["clean_rest"])==(1024,208)
    actual=s.profile(tmp_path)
    assert len(actual)==4881
    assert actual[318,150]==0 and actual[347,111]==5


def test_one_native_score(exe,tmp_path):
    _,rows=s.invoke(exe,tmp_path,1,(318,1,3,150),(318,))
    x=s.profile(tmp_path)
    assert x[318,150]==3
    assert rows[0]["active"]==0 and rows[0]["ticks"]==830
    step=next(v for v in s.csv_rows(tmp_path/"choices.csv") if v["tick"]=="150")
    assert step["energy"]=="219" and step["score3"]=="22"
