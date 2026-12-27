from collections import Counter
import pytest
from examples.research.duet.experience.memory import anatomy as a, enumerate_paths as e


def test_signed_wiring():
    counts=Counter(r[6] for r in e.records())
    assert counts=={"absent":713,"loop":8,"direct":8}
    assert e.classify((1,0,-1,1,-1,1))==("loop",0,1)
    assert e.classify((1,1,0,-1,0,0))==("direct",0,1)


def test_anatomy_panel():
    keys=a.cases()
    assert len(keys)==2*96 and len(set(keys))==len(keys)
    rows=[list(map(str,(*keys[0],time)))+["0"]*(len(a.HEADER)-5) for time in a.READ]
    a.validate(keys[0],rows)
    for k in ("direct_count","loop_count","direct_broken","loop_uid","loop_tick","coded"):
        bad=[r.copy() for r in rows]
        bad[7][a.HEADER.index(k)]="1"
        with pytest.raises(ValueError):
            a.validate(keys[0],bad)
