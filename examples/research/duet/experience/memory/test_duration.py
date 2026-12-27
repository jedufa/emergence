from pathlib import Path
import numpy as np
import pytest
from examples.research.duet.experience.memory import duration as d


def fake_rows():
    key=d.a.seeds(0)
    rows=[]
    for s in d.STAGES:
        r=[str(x) for x in (*key,s)]+["0"]*(len(d.a.HEADER)-4)
        if s=="initial":
            r[8]="256"
        rows.append(r)
    return rows


def test_checks():
    key=d.a.seeds(0)
    assert len(d.validate(key,fake_rows()))==49
    for stage in ("7","12_own_start","24_control","21"):
        rows=fake_rows()
        rows[d.STAGES.index(stage)][d.a.HEADER.index("ticks")]="1"
        rows[d.STAGES.index(stage)][d.a.HEADER.index("decisions")]="1"
        with pytest.raises(ValueError):
            d.validate(key,rows)
    with pytest.raises(ValueError):
        d.previous(Path(__file__))


def test_absent_sources():
    def block():
        return {k:np.zeros(1,dtype=int) for k in d.a.HEADER}
    data={s:block() for s in d.STAGES}
    old={s:block() for s in d.a.STAGES}
    old["own"]["alive"][0]=1
    scores=d.effects(data,old)
    assert len(scores)==20
    assert scores["12_own_gain"][0]==-1
    assert scores["24_spread"][0]==0
