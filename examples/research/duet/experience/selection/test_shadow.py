import numpy as np
from pathlib import Path
import subprocess
import pytest
from examples.research.duet.experience.selection import selection as s


def test_native_and_observed(tmp_path):
    exe=tmp_path/"parity"
    subprocess.run(s.a.explore.FLAGS+["-DDUET_UNITS=2",Path(__file__).with_name("parity.cpp"),
                                      "-o",exe],check=True)
    subprocess.run([exe],check=True)


def test_same_origins():
    assert len(set(s.cases()))==192
    assert len({k for seed,host,_,_ in s.cases() for k in (seed,host)})==192
    d={(p,n,t):{k:np.zeros(2,dtype=int) for k in s.HEADER}
       for n,t in s.STAGES for p in s.PERIODS}
    x=d[8,6,"train"]
    x["alive"][0]=100
    x["active_gather"][0]=60
    x["s1_gather"][0]=40
    out=s.effects(d)
    assert len(out)==24 and out["6_gather_contrast"].tolist()==[.5,0]


def test_empty_and_tampered():
    key=next(s.cases())
    rows=[list(map(str,(*key,n,t)))+["0"]*(len(s.HEADER)-6) for n,t in s.STAGES]
    s.validate(key,rows)
    for i,k in ((1,"active_path"),(12,"s1_gather"),(28,"checked"),(29,"steady")):
        bad=[r.copy() for r in rows]
        bad[i][s.HEADER.index(k)]="1"
        with pytest.raises(ValueError):
            s.validate(key,bad)
