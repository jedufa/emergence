import numpy as np
import pytest
from examples.research.duet.experience.memory import unbroken as u


def test_forks_and_schedule():
    keys=u.cases()
    assert len(set(keys))==u.N==96 and keys==u.cases()
    assert all(1700000000<=s<1900000000 and (b,n)==(144,2) for s,b,n in keys)
    rows=[list(map(str,(*keys[0],s)))+["0"]*(len(u.HEADER)-4) for s in u.STAGES]
    u.validate(keys[0],rows)
    assert len(rows)==44
    for stage in ("source7","early1","hard1","repeat1","mild2","mild_repeat4"):
        changed=[r.copy() for r in rows]
        for k in ("decisions","ticks"):
            changed[u.STAGES.index(stage)][u.HEADER.index(k)]="1"
        with pytest.raises(ValueError):
            u.validate(keys[0],changed)


def test_timing_interaction_and_late_interval():
    d={s:{k:np.zeros(1,dtype=int) for k in ("alive","breeders")} for s in u.STAGES}
    d["hard2"]["breeders"][0]=20
    d["hard3"]["breeders"][0]=7
    d["repeat4"]["breeders"][0]=3
    for s in ("mild4","mild_repeat4","hard4"):
        d[s]["alive"][0]=512
    a=u.effects(d)
    assert len(a)==8
    assert a["hard_breeders"][0]==4
    assert a["hard_early"][0]==1
    assert a["interaction"][0]==1
