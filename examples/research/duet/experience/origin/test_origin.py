"""Use earlier development keys only. No acquisition panel needed."""
import csv
from pathlib import Path
import subprocess
import sys

import pytest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin import trace


def test_replay(tmp_path):
    root=Path(__file__).parent
    original=tmp_path/"acquire"
    exe=tmp_path/"trace"
    for src,dest in ((root.parent/"memory"/"acquire.cpp",original),(root/"trace.cpp",exe)):
        subprocess.run(trace.FLAGS+[src,"-o",dest],check=True)
    key=1050000013,1060000019,2
    raw=subprocess.check_output([original],text=True,input=f"{key[0]} {key[1]}\n")
    checks=list(csv.reader(raw.splitlines()))[:9]
    assert checks[-1][3]=="own"
    rows=trace.replay(exe,key,checks)
    with pytest.raises(ValueError):
        trace.validate(key,rows[:-1],trace.by_stage(checks))
    event=next(r for r in rows if r[trace.FIELDS.index("tick")]!="0")
    event[trace.FIELDS.index("changes")]="90"
    with pytest.raises(ValueError):
        trace.validate(key,rows,trace.by_stage(checks))


def test_diploid_expression():
    # Input at both units and a negative 0->1 link gated by ordering.
    a=[0]*22
    a[0]=a[3]=1
    b=[0]*22
    b[1]=1
    b[6]=-1
    b[8+2*5+1]=1
    def encoded(v):
        return "".join(str(x+3) for x in v)
    assert trace.motif(a)==trace.motif(b)==(-1,0)
    assert trace.motif(trace.genome(encoded(a),encoded(b)))==(1,1)
    b[8+2*5+1]=0
    assert trace.motif(trace.genome(encoded(a),encoded(b)))==(1,0)
    b[6]=1
    assert trace.motif(trace.genome(encoded(a),encoded(b)))==(-1,0)
