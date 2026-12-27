import csv
import subprocess
import pytest
import numpy as np
from examples.research.duet.experience.memory import acquire as a, links, rank, small


def test_disjoint():
    keys=[a.seeds(i) for i in range(a.N)]+[(*a.explore.dev(i),2) for i in range(4)]
    assert len({s for k in keys for s in k[:2]})==len(keys)*2
    assert [len(list(g())) for g in (a.explore.base,links.grid,rank.grid,small.grid)]==[31,31,34,32]
    with pytest.raises(ValueError):
        a.seeds(a.N)


def test_blank_and_selective(tmp_path):
    exe=tmp_path/"fixture"
    subprocess.run(a.explore.FLAGS+["-DDUET_UNITS=2",a.explore.P/"mechanism.cpp","-o",exe],check=True)
    subprocess.run([exe],check=True)


def test_development(tmp_path):
    dest=tmp_path/"data.csv"
    key=(*a.explore.dev(0),2)
    a.explore.run(dest,1,[key],a.explore.P/"acquire.cpp",a.HEADER,a.validate)
    with dest.open() as f:
        rows=list(csv.reader(f))[1:]
    def value(stage,name):
        return int(rows[a.STAGES.index(stage)][a.HEADER.index(name)])
    assert value("own","matched")>0 and value("own","coded")>0
    assert value("own","inexact")==value("cut","prefer")==0
    assert value("own","breeders")==value("keep","breeders")
    assert value("drop_start","decisions")==value("same_start","decisions")
    with pytest.raises(ValueError):
        a.load(dest,n=1)  # a development key cannot enter the prospective set
    for stage,name in [("initial","carry"),("own","absent"),("same","mutations"),
                       ("cut","avoid"),("strict","coded"),("1","altered")]:
        broken=[r.copy() for r in rows]
        broken[a.STAGES.index(stage)][a.HEADER.index(name)]="99999999"
        with pytest.raises(ValueError):
            a.validate(key,broken)


def test_empty_origins_count():
    data={s:{k:np.zeros(2,dtype=int) for k in a.HEADER} for s in a.STAGES}
    data["own"]["prefer"][0]=data["own"]["matched"][0]=500
    assert a.effects(data)["direction"].tolist()==[1,0]
    assert len(a.effects(data))==9
