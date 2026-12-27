"""Check time order, isolation and measurement for post-action W32 feedback."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet.experience import confirm, screen, transport


def test_disjoint_feedback_panels():
    keys=[study.seeds(i) for study in (confirm,transport) for i in range(study.N)]
    assert len({k for key in keys for k in key[:2]})==384
    assert {q[2:] for q in keys}=={(8,8)}
    assert len(confirm.STAGES)==len(set(confirm.STAGES))==24
    assert len(transport.STAGES)==len(set(transport.STAGES))==56


def test_whole_origin_means_and_comparators():
    d={k:{field:np.zeros(2,dtype=int) for field in confirm.HEADER if field!="stage"}
       for k in confirm.STAGES}
    d["own"]["paired"][:]=[20,0]
    d["own"]["up"][:]=[14,0]
    d["own"]["down"][:]=[2,0]
    d["own"]["breeders"][:]=[10,2]
    d["unrelated"]["breeders"][:]=[1,6]
    d["inverted"]["breeders"][:]=[3,2]
    d["own"]["alive"][:]=[8,0]
    d["ongoing_blind"]["breeders"][:]=[5,0]
    x=confirm.effects(d)
    assert len(x)==11
    assert x["response"].tolist()==[.6,0]
    assert x["signed_feedback"].tolist()==[7,-4]
    assert x["majority"].tolist()==[.5,-.5]
    assert x["ongoing"].tolist()==[-5,0]


def test_transport_uses_second_window_only_and_does_not_mix_thresholds():
    d={k:dict(alive=np.array([0,5]),breeders=np.array([0,6])) for k in transport.STAGES}
    d["4_flux_start"]["breeders"][:]=[78,99]
    d["4_ordinary"]["alive"][:]=[1,1]
    d["4_pay61"]["breeders"][:]=[5,0]
    d["4_blind61"]["breeders"][:]=[0,2]
    d["4_random"]["breeders"][:]=[1,0]
    x=transport.effects(d)
    assert len(x)==9
    assert x["recipient"].tolist()==[-1,0]
    assert x["threshold"].tolist()==[5,-2]
    assert x["feedback"].tolist()==[-1,0]


def records(study,header):
    rows=[]
    for name in study.STAGES:
        rec=dict.fromkeys(header[5:],0)
        if name=="probe":
            rec.update(alive=256,contexts=1792)
        rows.append(list(map(str,(*study.seeds(0),name,*rec.values()))))
    return rows


@pytest.mark.parametrize("stage,field",[
    ("own","up"),("ongoing","checked"),("blind","mutations"),("probe","ticks"),
    ("384","bad"),("iid","after_neg"),("inverted","prev_zero"),("own","paired")])
def test_bad_counterfactual_record(stage,field):
    rows=records(confirm,confirm.HEADER)
    confirm.validate(confirm.seeds(0),rows)
    rows[confirm.STAGES.index(stage)][confirm.HEADER.index(field)]="1"
    with pytest.raises(ValueError):
        confirm.validate(confirm.seeds(0),rows)


def test_no_resurrection_between_intervals():
    rows=records(transport,screen.HEADER)
    transport.validate(transport.seeds(0),rows)
    rows[transport.STAGES.index("4_flux")][screen.HEADER.index("ticks")]="1"
    with pytest.raises(ValueError,match="restarted"):
        transport.validate(transport.seeds(0),rows)


@pytest.mark.skipif(not shutil.which("g++"),reason="requires C++20")
def test_energy_history_is_personal_and_split_at_observation_only(tmp_path):
    base=Path(__file__).resolve().parents[1]/"examples/research/duet/experience"
    code=tmp_path/"test.cpp"
    code.write_text(r'''
#include "sense.hpp"
int main() {
    using namespace experience;
    WorldRisk risk(345u,8);
    bool different=false;
    for (int j=0;j<kSites;++j) {
        assert(risk.stamp[j]<8 && !risk.bad(j,8,0) && risk.bad(j,9,1024));
        const int start=8-risk.stamp[j];
        const bool x=risk.bad(j,start,384);
        for (int k=1;k<8;++k) assert(x==risk.bad(j,start+k,384));
        different |= x!=risk.bad(j,start+8,384);
    }
    assert(different);
    auto p=std::make_unique<State>(345u,Env{1,1,1,96});
    for (int j=0;j<kInitialPopulation;++j) {
        // Hidden state records exactly the most recent delta sign.
        // Make it homozygous so segregation cannot lose this test property.
        for (auto& copy:p->agents[j].g.copy) {
            copy[0]=1;
            copy[out+5*n]=1;
        }
    }
    auto q=std::make_unique<State>(*p);
    Rig a{},b{};
    a.play(*p,risk,256,256,0,own,true,1,true);
    b.play(*q,risk,109,256,0,own,true);
    b.play(*q,risk,147,256,0,own,true);
    assert(a.audit.checked>0 && a.audit.paired>0);
    assert(!std::memcmp(p->w.row,q->w.row,kStateBytes));
    for (int j=0;j<kCapacity;++j) if (p->w.alive(j)) {
        assert(p->agents[j].h==q->agents[j].h);
        assert(p->agents[j].h[0]==a.prev[j]);
        if (field<std::uint16_t>(p->w.row,kAgeOffset)[j]==0) {
            assert(a.prev[j]==0 && !a.sampled[j]);
            assert(p->agents[j].h==Hidden{});
        }
    }
}
''')
    subprocess.run(screen.FLAGS+["-I",base,code,"-o",tmp_path/"test"],check=True)
    subprocess.run([tmp_path/"test"],check=True,cwd=tmp_path)
