"""Accounting and replay tests for a single retrospective intervention."""
import csv
import subprocess

import pytest

from examples.research.duet.experience.edge63 import study


def synthetic(**changes):
    x=dict.fromkeys(study.HEADER,0)
    x.update(arm="intact",weather=study.SEED,phase="source",original=-1,retained=-1,
             pre_negative=11,pre_exact=11,start=48000,ticks=2400,active=2,seen=1,
             negative=1,exact=0,tagged=2,continuous=1,unchanged=0,expressed=1,carriers=2)
    x.update(changes)
    return list(map(str,x.values()))


def test_continuous_sign_allows_allele_change():
    x=study.parse(synthetic(),"intact",study.SEED)
    assert x["continuous"] and not x["unchanged"] and not x["exact"]
    for change in (dict(unchanged=1),dict(carriers=0),dict(negative=0),dict(continuous=3),
                   dict(seen=0),dict(retained=0),dict(first_later=50300)):
        with pytest.raises(ValueError):
            study.parse(synthetic(**change),"intact",study.SEED)


def test_restoration_and_later_edits_are_separate():
    x=synthetic(arm="prevent",retained=0,continuous=0,unchanged=2,expressed=0,
                later=1,first_later=50100)
    assert study.parse(x,"prevent",study.SEED)["later"]==1
    x[study.HEADER.index("continuous")]="1"
    with pytest.raises(ValueError):
        study.parse(x,"prevent",study.SEED)
    with pytest.raises(ValueError):
        study.validate([])
    with pytest.raises(ValueError):
        study.archive([x],None)


def test_first_change_and_uninterrupted_agreement(tmp_path):
    exe=tmp_path/"divergence"
    subprocess.run(study.FLAGS+[study.HERE/"divergence.cpp","-o",exe],check=True)
    records=list(csv.DictReader(subprocess.check_output([exe],text=True).splitlines()))
    assert [int(r["end"]) for r in records]==[49934,49934,49942,49942,52216]
    assert list(records[0].values())==["action","49934","155667","881","66","0","5"]
    assert records[-1]["intact"]=="512" and records[-1]["prevent"]=="509"
