"""Guard matched origins, second-window counts and impossible intervention records."""
from collections import Counter
import csv
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet import (
    absence, agreement, bridge, establish, order, panel, pressure, recovery, reserve,
    spacing, tables, taper,
)


def test_all_confirmations_use_distinct_starts():
    seen=set()
    for study in (panel, absence, spacing, order, establish, recovery):
        keys = ([key[:4] for key in list(order.cases())[::3]] if study==order
                else [study.seeds(i) for i in range(study.N)])
        assert Counter(k[2:] for k in keys)=={
            (a,b):study.N//4 for a in (1,-1) for b in (1,-1)}
        for key in keys:
            for seed in key[:2]:
                assert seed not in seen
                seen.add(seed)


def empty(header,identities):
    return [list(map(str,key))+["0"]*(len(header)-len(key)) for key in identities]


def test_bridge_protocol_and_validator():
    seed=establish.seeds(4)
    assert len(establish.ORDER)==36
    rows=empty(bridge.HEADER,[(*seed,a,s) for a,s in establish.ORDER])
    def check():
        bridge.validate(seed,rows,establish.CURVES,extended=True)
    check()
    rows[4][6]="2"
    with pytest.raises(ValueError,match="no-step"):
        check()
    rows[4][6]="0"
    rows[-1][bridge.HEADER.index("mutations")]="1"
    with pytest.raises(ValueError,match="mutation"):
        check()
    rows.pop()
    with pytest.raises(ValueError,match="incomplete"):
        check()


def test_establishment_includes_swapped_timing_and_absent_donors(tmp_path):
    d={k:dict(alive=np.array([0,5]),breeders=np.array([0,6])) for k in establish.ORDER}
    d[3,"swap_lags"]["breeders"][1]=8
    d[1,"intact"]["alive"][1]=0
    x=establish.effects(d)
    assert len(x)==7
    assert x["above_half"].tolist()==[-.5,.5]
    assert x["far_vs_flat"].tolist()==[0,1]
    assert x["timing"].tolist()==[0,-2]
    p=tmp_path/"short.csv"
    with p.open("w") as f:
        csv.writer(f).writerow(bridge.HEADER)
    with pytest.raises(ValueError,match="incomplete"):
        establish.load(p)


def test_recovery_late_counts_exclude_start_and_do_not_pool_origins(tmp_path):
    d={k:{field:np.zeros(2,dtype=int) for field in recovery.HEADER if field not in ("path","stage")}
       for k in recovery.ORDER}
    d["transport","flux_start"]["breeders"][:]=[99,99]
    d["transport","flux"]["breeders"][:]=[12,0]
    d["transport","a3"]["breeders"][:]=[11,0]
    d["transport","b0"]["breeders"][:]=[0,6]
    d["transport","low"]["alive"][:]=[3,0]
    d["transport","on"]["alive"][:]=[0,7]
    d["sink","native"]["alive"][:]=[4,4]
    x=recovery.effects(d)
    assert len(x)==9
    assert x["timing"].tolist()==[1,-6] and x["cut"].tolist()==[12,0]
    assert x["ongoing"].tolist()==[-.5,.5] and x["rate"].tolist()==[1,-1]
    assert x["all_native"].tolist()==[0,0]
    for v in d.values():
        v["a"][:]=[1,-1]
        v["b"][:]=[1,-1]
    # Exercise export without a grid. Use a single arm with all sign pairs.
    arm={k:np.zeros(4,dtype=int) for k in next(iter(d.values()))}
    arm["a"][:]=[1,-1,1,-1]
    arm["b"][:]=[1,1,-1,-1]
    tables.export(tmp_path,{"arm":arm},{"demo":np.arange(4)})
    assert {p.name for p in tmp_path.iterdir()}=={"arms.csv","origins.csv","directions.csv"}


@pytest.mark.parametrize("column,value,error",[
    ("alive",513,"totals"),("local",1,"totals"),("mutations",1,"mutation"),
    ("ggg",1,"decision"),("alive",1,"extinct"),("seed",0,"identity")])
def test_recovery_validation(column,value,error):
    key=recovery.seeds(0)
    rows=empty(recovery.HEADER,[(*key,path,k) for path,k in recovery.ORDER])
    assert len(rows)==53
    recovery.validate(key,rows)
    rows[-1][recovery.HEADER.index(column)]=str(value)
    with pytest.raises(ValueError,match=error):
        recovery.validate(key,rows)


@pytest.mark.parametrize("study",[taper,reserve])
def test_reconstruction_and_newborn_counts(study):
    key=panel.seeds(0)
    if study is reserve:
        paths=[(30,1,0)]+[(m,c,t) for m,c in reserve.ARMS for t in reserve.TIMES]
    else:
        paths=[(-1,"hard")]+[(a,k) for a in taper.ARMS for k in taper.STAGES]
    rows=empty(study.HEADER,[(*key,*suffix) for suffix in paths])
    refs={name:{k:[0] for k in panel.HEADER[10:27]} for name in panel.ORDER}
    study.validate(0,rows,refs)
    rows[-1][study.HEADER.index("breeders")]="1"
    with pytest.raises(ValueError,match="totals"):
        study.validate(0,rows,refs)
    rows[-1][study.HEADER.index("breeders")]="0"
    rows[0][study.HEADER.index("births")]="1"
    with pytest.raises(ValueError,match="replay"):
        study.validate(0,rows,refs)


def test_agreement_masks_require_both_patterns_and_a_real_delay():
    key=next(agreement.cases())
    rows=empty(agreement.HEADER,[(*key,k) for k in agreement.ORDER])
    for row in rows[4:6]:
        row[8]="256"
        row[25]=str(panel.DEN)
    agreement.validate(key,rows)
    rows[5][25]="0"
    rows[5][34]=str(panel.DEN)
    rows[5][-1]="256"
    with pytest.raises(ValueError,match="cut"):
        agreement.validate(key,rows)
    with pytest.raises(ValueError,match="incomplete"):
        pressure.validate(next(pressure.cases()),rows)


@pytest.mark.skipif(not shutil.which("g++"),reason="requires C++20")
def test_agreement_hazard_truth_table_and_heritable_nonlinearity(tmp_path):
    base=Path(__file__).resolve().parents[1]/"examples/research/duet"
    code=tmp_path/"core.cpp"
    code.write_text(r'''
#define DUET_ACTIVATION 1
#define DUET_UNITS 4
#include "probe.hpp"
int main() {
    using namespace duet;
    static_assert(loci==56);
    Trial q{1,1024,1024,0,1};
    for (int c=0;c<4;++c) {
        assert(spoiled({}, {}, c, q)==(c!=0));
        q.diagonal=0;
        for (unsigned r=0;r<1024;++r)
            assert(spoiled(uint4{0,0,r,0}, {}, c, q)==(c==1 || c==2));
        q.diagonal=-1;
    }
    Genes g{};
    // Construct a test circuit that delays A, then measures magnitude.
    g.copy[0][0]=1;
    g.copy[0][n+1]=1;
    g.copy[0][rec+n]=1;
    g.copy[0][intercept+1]=1;
    for (int a:{-1,1}) for (int b:{-1,1}) {
        auto h=g.next({},a,1);
        assert(g.next(h,1,b)[1]==int(a==b));
    }
}
''')
    subprocess.run(panel.FLAGS+["-I",base,code,"-o",tmp_path/"core"],check=True)
    subprocess.run([tmp_path/"core"],check=True)
