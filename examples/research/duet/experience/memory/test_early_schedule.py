import numpy as np
import pytest
from examples.research.duet.experience.memory import establish as m


def test_seeds_and_continuity():
    keys=m.cases()
    assert len(set(keys))==3*96 and len({v for k in keys for v in k[:2]})==192
    rows=[list(map(str,(*keys[1],t)))+["0"]*(len(m.HEADER)-5) for t in m.STAGES]
    m.validate(keys[1],rows)
    for stage in ("3","24","own_start","same_start"):
        bad=[r.copy() for r in rows]
        for k in ("decisions","ticks"):
            bad[m.STAGES.index(stage)][m.HEADER.index(k)]="1"
        with pytest.raises(ValueError):
            m.validate(keys[1],bad)


def test_treatment_order():
    d={(name,t):{k:np.zeros(1,dtype=int) for k in ("alive","breeders")}
       for name in m.NAMES for t in m.STAGES}
    d["constant","6"]["alive"][0]=100
    d["gentle","own"]["alive"][0]=1
    assert len(m.effects(d))==15
    assert m.effects(d)["early_over_constant"][0]==-1
    assert m.effects(d)["challenge_over_matched"][0]==1
