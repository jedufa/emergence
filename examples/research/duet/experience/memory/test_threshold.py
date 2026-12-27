import numpy as np
import pytest
from examples.research.duet.experience.memory import threshold as t


def test_separate_origins_and_windows():
    keys=t.cases()
    assert len(set(keys))==96 and len(t.STAGES)==28
    rows=[list(map(str,(*keys[0],s)))+["0"]*(len(t.HEADER)-4) for s in t.STAGES]
    for k in ("decisions","ticks"):
        rows[0][t.HEADER.index(k)]="256" if k=="decisions" else "1"
    t.validate(keys[0],rows)
    rows[0][t.HEADER.index("steady")]="1"
    with pytest.raises(ValueError):
        t.validate(keys[0],rows)


def test_timing_interaction():
    def block():
        return {k:np.zeros(1,dtype=int) for k in ("alive","breeders")}
    d={s:block() for s in t.STAGES}
    ref={(phase,name):block() for phase in (6,24) for name in ("source","ongoing")}
    d["early"]["alive"][0]=10
    ref[24,"ongoing"]["alive"][0]=23
    d["late"]["breeders"][0]=7
    a=t.effects(d,ref)
    assert len(a)==7 and a["interaction"][0]==2
    assert a["late_breeders"][0]==-7
