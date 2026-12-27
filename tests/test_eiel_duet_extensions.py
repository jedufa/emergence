"""Sanity checks for paired interventions, sampling and exposure schedules."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet import absence, depth, order, panel, spacing


def test_new_origins_are_disjoint_and_balanced():
    groups = []
    for study in (panel,absence,spacing):
        rows = [study.seeds(i) for i in range(study.N)]
        assert Counter(r[-2:] for r in rows) == {(a,b):study.N//4 for a in (-1,1) for b in (-1,1)}
        groups.extend(rows)
    rows = list(order.cases())
    assert len(rows)==3*order.N and len(set(rows))==len(rows)
    for i in range(order.N):
        a,b,c = rows[3*i:3*i+3]
        assert a[:6] == b[:6] == c[:6]
        assert [x[6] for x in (a,b,c)] == [3,0,5]
        groups.append(a[:4])
    assert len({seed for row in groups for seed in row[:2]}) == 2*len(groups)


def test_return_and_transfer_are_separate_endpoints():
    d = {k:dict(alive=np.array([0,5]),a2=np.array([0,0]),b1=np.array([0,0]),joint=np.array([0,0]))
         for k in absence.ORDER}
    d["pulses","return"]["alive"] = np.array([4,0])
    x = absence.effects(d)
    assert len(x)==12
    assert x["pulses"].tolist()==[0,0]
    assert x["return_to_source"].tolist()==[1,-1]


def test_spacing_uses_the_two_different_mutation_interventions():
    data = {k:dict(alive=np.array([0,1]),a2=np.array([0,0])) for k in spacing.ORDER}
    data["no_network","transfer"]["alive"]=np.array([2,0])
    data["no_native","probe"]["a2"]=np.array([0,panel.DEN])
    x = spacing.effects(data)
    assert len(x)==13
    assert x["mutation_difference"].tolist()==[1,-1]
    assert x["response_difference"].tolist()==[0,-1]


def test_longer_cues_use_per_origin_maxima_and_signed_lags():
    d = {(path,k):{f:np.zeros(2,dtype=int) for f in depth.HEADER if f!="stage"}
         for path in order.PROFILES for k in order.ORDER}
    d["far","intact"]["breeders"][:] = [8,2]
    d["far","swap_lags"]["breeders"][:] = [6,0]
    d["far","b4"]["breeders"][:] = [1,9]
    d["far","probe"]["b3"][:] = [56,26]
    d["far","probe"]["b2"][:] = [-70,0]
    d["far","probe"]["b1"][:] = [12,-20]
    x = order.effects(d)
    assert len(x)==7
    assert x["timing"].tolist()==[2,-7]
    assert x["b_specific"]*panel.DEN == pytest.approx([-14,6])


@pytest.mark.skipif(not shutil.which("g++"), reason="requires C++20")
def test_actual_exposure_blocks_and_recency(tmp_path):
    exe=tmp_path/"spacing"
    source=Path(__file__).resolve().parents[1]/"examples/research/duet/spacing.cpp"
    subprocess.run(["g++","-std=c++20","-O1","-fno-strict-aliasing",source,"-o",exe],check=True)
    data = subprocess.check_output([exe,"blocks"],text=True)
    blocks = defaultdict(list)
    for mode,k in csv.reader(data.splitlines()):
        blocks[mode].append(int(k))
    for mode in ("pulses","ends","middle"):
        ticks = blocks[mode]
        assert (len(ticks),ticks[0],ticks[-1],sum(ticks))==(24,0,89,1068)
    assert blocks["last"]==[88,89]
    assert blocks["recent"]==list(range(66,90))
    assert blocks["front"]==list(range(24))
    assert blocks["pulses"]==[k for k in range(96) if k%8<2]
    assert blocks["both"]==list(range(96))
