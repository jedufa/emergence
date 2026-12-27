"""Validation on synthetic records and old development keys only."""
import csv
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet.experience.independent import compiler, study


@pytest.mark.skipif(not shutil.which("g++"),reason="requires C++20")
def test_controller_and_host(tmp_path):
    exe=compiler.build(tmp_path,source="checks.cpp")
    text=subprocess.check_output([exe],cwd=tmp_path,text=True)
    missing=list(csv.reader(text.splitlines()))
    assert len(missing)==2*len(study.ARMS)
    for row in missing:
        assert len(row)==len(study.HEADER)
        assert not any(map(int,row[6:35]+row[36:]))


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("requires C++20")
    tmp=tmp_path_factory.mktemp("old")
    key=study.old(0)
    request=" ".join(map(str,(*key,study.MODEL,study.RISK,6)))+"\n"
    def run(observe):
        exe=compiler.build(tmp,observe=observe)
        text=subprocess.check_output([exe],input=request,text=True)
        return list(csv.reader(text.splitlines()))
    rows=study.validate(key,run(True),6)
    assert [r[:10]+r[35:] for r in rows]==run(False)
    return rows


def test_payment_observer_matches_unmodified_run(observed):
    index=study.HEADER.index
    first=observed[0]
    assert int(first[index("founders")])==256
    assert int(first[index("first")])>0
    assert int(first[index("least")])>=30
    assert len(observed)==26


@pytest.mark.parametrize("column",["founders","first","least","changed","phase","units"])
def test_damage_rejected(observed,column):
    broken=[r[:] for r in observed]
    broken[0][study.HEADER.index(column)]="0"
    with pytest.raises(ValueError):
        study.validate(study.old(0),broken,6)


def test_paired_contrasts_and_missing_observations():
    d={k:dict(alive=np.array([0,0,0]),breeders=np.array([0,0,0]))
       for k in study.layout(study.PHASES)}
    for arm,values in (("ongoing",[3,2,0]),("cut_on",[2,0,0]),("same_on",[0,9,0]),
                       ("drop_on",[0,1,0]),("keep",[2,5,0]),("same",[1,0,0]),("cut",[0,2,0])):
        d[study.PHASES,arm]["breeders"]=np.array(values)
    d[study.PHASES,"ongoing"]["alive"]=np.array([500,0,0])
    d[study.EARLY,"ongoing"]["alive"]=np.array([0,7,0])
    d[study.PHASES,"intact"].update(matched=np.array([4,8,0]),
                                    prefer=np.array([3,1,0]),avoid=np.array([1,3,0]))
    x=study.effects(d)
    assert len(x)==10
    np.testing.assert_array_equal(x["ongoing"],[.5,-.5,-.5])
    np.testing.assert_array_equal(x["ongoing_memory"],[1,-7,0])
    np.testing.assert_array_equal(x["ongoing_delta"],[3,1,0])
    np.testing.assert_array_equal(x["isolated"],[1,3,0])
    np.testing.assert_array_equal(x["choice"],[.5,-.25,0])
    np.testing.assert_array_equal(x["longer"],[1,-1,0])


def test_audit_rechecks_joint_origin_resampling(tmp_path):
    from examples.research.duet.experience.independent import audit

    cases=[]
    for i in range(13):
        case={k:dict(alive=0,breeders=0,matched=0,prefer=0,avoid=0)
              for k in study.layout(study.PHASES)}
        case[24,"intact"].update(alive=int(i%3==0),breeders=i*11,matched=i*6,prefer=i*2)
        case[24,"ongoing"].update(alive=int(i%2==0),breeders=i*10)
        case[6,"ongoing"].update(alive=int(i%7==0))
        case[24,"same_on"].update(breeders=i*7)
        case[24,"cut_on"].update(breeders=(12-i)*2)
        cases.append(case)
    data={name:{k:np.array([case[name][k] for case in cases])
                for k in record}
          for name,record in cases[0].items()}
    report=study.summarize(study.effects(data),seed=134771,draws=20000)
    path=tmp_path/"effects.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    audit.audit(cases,path)
    cases[0][24,"intact"]["breeders"]+=1
    with pytest.raises(ValueError,match="frozen_memory"):
        audit.audit(cases,path)


def test_sign_controls_detect_divergence():
    from examples.research.duet.experience.independent import audit

    example={(24,k+s):dict(alive=256,matched=i,altered=i**2)
             for i,k in enumerate(study.ARMS) for s in ("","_start")}
    audit.verify_sign_controls(example)
    example[24,"drop_on_start"]["alive"]-=1
    with pytest.raises(ValueError,match="same_on and drop_on"):
        audit.verify_sign_controls(example)
