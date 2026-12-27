import numpy as np
import pytest
from examples.research.duet.experience.memory import inplace as ip


def test_seeds_and_clocks():
    keys=ip.cases()
    assert len(set(keys))==ip.N==96 and keys==ip.cases()
    assert all(1400000000<=k[0]<1500000000 and k[1:]==(28800,2) for k in keys)
    rows=[list(map(str,(*keys[0],s)))+["0"]*(len(ip.HEADER)-4) for s in ip.STAGES]
    ip.validate(keys[0],rows)
    assert len(rows)==84
    for stage in ("source11","risk1","price2","both_off3","ramp_off8"):
        c=[r.copy() for r in rows]
        for k in ("decisions","ticks"):
            c[ip.STAGES.index(stage)][ip.HEADER.index(k)]="1"
        with pytest.raises(ValueError):
            ip.validate(keys[0],c)


def test_late_interval_and_extinction():
    d={s:{k:np.zeros(1,dtype=int) for k in ("alive","breeders")} for s in ip.STAGES}
    d["ramp4"]["breeders"][0]=20
    d["ramp5"]["breeders"][0]=7
    d["step8"]["breeders"][0]=3
    d["risk8"]["alive"][0]=512
    a=ip.effects(d)
    assert len(a)==16
    assert a["gradual_breeders"][0]==4
    assert a["ramp_breeders"][0]==7
    assert a["interaction"][0]==-1
