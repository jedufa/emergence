import numpy as np
import pytest
from examples.research.duet.experience.selection import merit as m


def test_paired_contrast_at_origin_level():
    d={k:{field:np.zeros(2,dtype=int) for field in m.HEADER} for k in m.STAGES}
    d["source24"]["alive"][0]=100
    d["source24"]["active_gather"][0]=80
    d["source24"]["s2_gather"][0]=40
    d["ongoing"]["alive"][0]=22
    d["s1"]["alive"][0]=13
    d["mixed"]["alive"][0]=30
    d["split"]["breeders"][0]=8
    d["other"]["breeders"][0]=9
    d["iidother"]["breeders"][0]=7
    d["iidfood"]["breeders"][0]=1
    results=m.effects(d)
    assert np.allclose(results["breeders_interaction"],[3,0])
    assert len(results)==18
    assert np.allclose(results["gather24"],[.7,0])
    assert np.allclose(results["survival_silent"],[.75,0])
    assert np.allclose(results["survival_mixed"],[0,0])
    assert np.allclose(results["breeders_split"],[-8,0])


def test_duplicate_arms_and_resurrection():
    keys=m.cases()
    assert len(set(keys))==96 and len(m.STAGES)==48
    rows=[list(map(str,(*keys[0],s)))+["0"]*(len(m.HEADER)-4) for s in m.STAGES]
    for k in ("decisions","ticks"):
        rows[0][m.HEADER.index(k)]="1"
    m.validate(keys[0],rows)
    for i,k in [(1,"births"),(25,"s2_gather"),(37,"alive")]:
        changed=[r.copy() for r in rows]
        changed[i][m.HEADER.index(k)]="1"
        with pytest.raises(ValueError):
            m.validate(keys[0],changed)
    with pytest.raises(ValueError):
        m.validate(keys[0],rows[:-1]+[rows[-2]])
