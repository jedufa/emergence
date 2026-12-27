import csv
import numpy as np
import pytest
from examples.research.duet.experience.contest import spread as s


def test_pilot_replay(tmp_path):
    path=tmp_path/"replay.csv"
    key=(*s.p.e.dev(0),2,1)
    s.p.e.run(path,1,[key],s.p.Path(__file__).with_name("spread.cpp"),s.HEADER,s.validate)
    with path.open() as f:
        rows=list(csv.reader(f))[1:]
    for stage,name in [(0,"two"),(3,"carriers"),(9,"het_exact"),(5,"changed")]:
        broken=[r.copy() for r in rows]
        broken[stage][s.HEADER.index(name)]="9999"
        with pytest.raises(ValueError):
            s.validate(key,broken)
    assert rows[3][s.HEADER.index("marked")]=="906"


def test_extinction_and_families():
    data={(length,arm,3600):{"alive":np.array([0,256]),"marked":np.array([0,32])}
          for length in s.LENGTHS for arm in s.ARMS}
    effects=s.effects(data)
    assert len(effects)==22
    assert effects["p8_rare_start"].tolist()==[-.0625,0]
    assert not np.any(effects["distribution"])
    alive=np.zeros(96)
    alive[[2,94]]=1
    assert [t[0] for t in s.cases({"6":{"alive":alive}})]==[s.d.a.seeds(i)[0] for i in (2,94)]
