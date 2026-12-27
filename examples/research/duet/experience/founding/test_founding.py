"""Founding-study checks using only synthetic arrays and earlier development keys."""
import csv
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet.experience.founding import compiler, compare, run


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
def test_policy_threshold_and_frozen_source(tmp_path):
    exe=compiler.build(tmp_path, source="checks.cpp")
    subprocess.run([exe], check=True, cwd=tmp_path)


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("requires C++20")
    tmp=tmp_path_factory.mktemp("old")
    key=run.development(0)
    setting=compare.PATHS["standard"]
    exe=compiler.build(tmp)
    raw=subprocess.check_output([exe], input=setting.request(key), text=True)
    records=run.validate(key, setting, list(csv.reader(raw.splitlines())))
    return tmp, records


def test_reproduces_reference(observed):
    tmp,rows=observed
    exe=tmp/"reference"
    source=Path(__file__).resolve().parents[1]/"moderate.cpp"
    subprocess.run(compiler.FLAGS+[source,"-o",exe],check=True)
    key=run.development(0)
    raw=subprocess.check_output([exe],input=f"{key[0]} {key[1]} 8 8\n",text=True)
    expected=[r for r in csv.reader(raw.splitlines()) if r[4] in run.STAGES]
    assert len(expected)==16
    assert [r[-len(run.screen.HEADER):] for r in rows]==expected


@pytest.mark.parametrize("field", ["threshold", "founders", "reached_direct", "repeat", "age", "least"])
def test_accounting_rejects_bad_record(observed,field):
    _,rows=observed
    bad=[r[:] for r in rows]
    bad[0][run.HEADER.index(field)-1]="0"
    with pytest.raises(ValueError):
        run.validate(run.development(0), compare.PATHS["standard"], bad)


def test_combined_success_and_paired_controls():
    # The second source has no donor. Blank recipient outcomes count as zero.
    def pair(values):
        return np.array(values)
    d={(name,stage):dict(alive=pair([500,0]), ticks=pair([2400,0]),
                         first_direct=pair([13,0]), direct=pair([20,0]),
                         breeders=pair([0,0]))
       for name in compare.PATHS for stage in run.STAGES}
    for arm,values in (("intact",[40,600]), ("last",[20,500]), ("drop",[38,0]),
                       ("ongoing",[44,3]), ("repeat",[45,32])):
        d["mild30",arm]["breeders"]=pair(values)
        d["mild30",arm]["alive"]=pair([512,512])
    d["strict","1"]["first_direct"]=pair([0,0])
    effects=compare.effects(d)
    assert len(effects)==10
    np.testing.assert_array_equal(effects["frozen"],[.5,-.5])
    np.testing.assert_array_equal(effects["earlier"],[2,0])
    np.testing.assert_array_equal(effects["duplicate"],[-1,0])
    np.testing.assert_array_equal(effects["first_payment"],[.65,0])


def test_audit_and_per_origin_resampling(tmp_path):
    from examples.research.duet.experience.founding import audit

    # Synthetic data. Neither keys nor simulator output are used here.
    cases=[]
    for i in range(8):
        records={}
        for name in audit.CONFIG:
            for stage in audit.STAGES:
                records[name,stage] = dict(alive=512, breeders=200, ticks=2400,
                                           first_direct=8, direct=19)
        if i%2==0:
            records["strict","6"]["alive"]=0
            records["strict","1"]["first_direct"]=0
            records["strict","1"]["direct"]=0
        if i%3==0:
            records["mild30","6"]["alive"]=0
        records["adjusted","1"]["first_direct"]=i
        records["mild30","last"]["breeders"]=120+i
        records["mild30","drop"]["breeders"]=134-i
        records["mild30","repeat"]["breeders"]=219-i
        cases.append(records)

    table={k:{v:np.array([case[k][v] for case in cases]) for v in x} for k,x in cases[0].items()}
    report=compare.confirm.panel.summarize(compare.effects(table),seed=126771,draws=20000)
    path=tmp_path/"effects.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    audit.audit(cases,path)
    cases[2]["strict","6"]["alive"]=512
    with pytest.raises(ValueError,match="original_cost"):
        audit.audit(cases,path)
