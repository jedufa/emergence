import csv
import subprocess
import numpy as np
import pytest
from examples.research.duet.experience.memory import flexible as f


def test_protocol():
    origins=set()
    for i,key in enumerate(f.cases()):
        assert key[3]==i%8
        origins.add(key[:2])
    assert len(origins)==96
    assert len({k for o in origins for k in o})==192
    assert not set(f.a.seeds(i)[:2] for i in range(96)) & origins
    d={m:{stage:{k:np.zeros(2,dtype=int) for k in f.HEADER}
          for stage in f.stages(i)} for i,m in enumerate(f.MODELS)}
    assert len(f.effects(d))==30


def test_paths(tmp_path):
    exe=tmp_path/"fixture"
    subprocess.run(f.a.explore.FLAGS+["-DDUET_UNITS=2",f.a.explore.P/"paths.cpp","-o",exe],check=True)
    subprocess.run([exe],check=True)


def test_open_development(tmp_path):
    path=tmp_path/"pilot.csv"
    key=(*f.a.explore.dev(0),2,0)
    f.a.explore.run(path,1,[key],f.a.explore.P/"open.cpp",f.HEADER,f.validate)
    with path.open() as file:
        rows=list(csv.reader(file))[1:]
    def value(s,k):
        return int(rows[f.stages(0).index(s)][f.HEADER.index(k)])
    assert value("own","path")==value("own","simple")==512
    assert value("own","matched")>0 and value("own","coded")>0
    assert not value("own","inexact") and not value("cut","prefer")
    with pytest.raises(ValueError):
        f.load(path,1)
    for s,k in (("6","loop"),("strict","checked"),("same","coded"),("1","altered")):
        bad=[r.copy() for r in rows]
        bad[f.stages(0).index(s)][f.HEADER.index(k)]="999999999"
        with pytest.raises(ValueError):
            f.validate(key,bad)
