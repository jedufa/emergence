"""Check time order, isolation and measurement for post-action W32 feedback."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet.experience import confirm, screen, transport, earned, pair, stationary, moderate, payment


def test_disjoint_feedback_panels():
    keys=[study.seeds(i) for study in (confirm,transport,earned,pair,stationary,moderate) for i in range(study.N)]
    assert len({k for key in keys for k in key[:2]})==1152
    assert {q[2:] for q in keys}=={(8,8)}
    assert len(confirm.STAGES)==len(set(confirm.STAGES))==24
    assert len(transport.STAGES)==len(set(transport.STAGES))==56
    assert len(earned.STAGES)==len(set(earned.STAGES))==38
    assert len(pair.STAGES)==len(set(pair.STAGES))==30
    assert len(stationary.STAGES)==len(set(stationary.STAGES))==50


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


def test_earned_separates_ecology_mutation_and_recent_change():
    d={k:dict(alive=np.array([0,5]),breeders=np.array([0,6])) for k in earned.STAGES}
    d["full_own_start"]["breeders"][:]=[99,99]
    d["full_random"]["breeders"][:]=[2,0]
    d["full_inverted"]["breeders"][:]=[1,3]
    d["full_blind"]["breeders"][:]=[0,1]
    d["full_ongoing"]["breeders"][:]=[5,0]
    d["full_immediate"]["breeders"][:]=[0,2]
    d["asym_own"]["alive"][:]=[1,1]
    d["static_own"]["alive"][:]=[0,0]
    x=earned.effects(d)
    assert len(x)==8
    assert x["symmetric"].tolist()==[-1,0] and x["transport"].tolist()==[0,1]
    assert x["older"].tolist()==[0,4] and x["feedback"].tolist()==[-2,3]
    assert x["continuing_feedback"].tolist()==[5,-6]


def test_earned_rejects_activity_after_extinction():
    rows=records(earned,screen.HEADER)
    earned.validate(earned.seeds(0),rows)
    rows[earned.STAGES.index("full_224")][screen.HEADER.index("ticks")]="1"
    with pytest.raises(ValueError,match="restarted"):
        earned.validate(earned.seeds(0),rows)


def test_two_readings_use_origin_specific_best_single_and_late_audit():
    d={k:{field:np.zeros(2,dtype=int) for field in pair.HEADER if field!="stage"}
       for k in pair.STAGES}
    d["2_own"]["breeders"][:]=[1,10]
    d["2_own_start"]["up"][:]=[99,99]
    d["2_own"]["up"][:]=[0,6]
    d["2_own"]["down"][:]=[0,2]
    d["2_own"]["paired"][:]=[0,10]
    d["2_last"]["breeders"][:]=[3,1]
    d["2_first"]["breeders"][:]=[2,4]
    d["2_keep"]["breeders"][:]=[2,4]
    x=pair.effects(d)
    assert len(x)==11
    assert x["live"].tolist()==[0,.4] and x["single"].tolist()==[-2,6]
    assert x["keep"].tolist()==[-1,3]
    rows=records(pair,pair.HEADER)
    pair.validate(pair.seeds(0),rows)
    rows[pair.STAGES.index("2_swap")][-1]="1"
    with pytest.raises(ValueError,match="misplaced"):
        pair.validate(pair.seeds(0),rows)


def test_stationary_distinguishes_source_failure_and_host_failure():
    rows=records(stationary,screen.HEADER)
    stationary.validate(stationary.seeds(0),rows)
    rows[stationary.STAGES.index("flat_own_start")][screen.HEADER.index("ticks")]="1"
    with pytest.raises(ValueError,match="blank"):
        stationary.validate(stationary.seeds(0),rows)
    d={k:dict(alive=np.array([0,5]),breeders=np.array([0,6])) for k in stationary.STAGES}
    d["flat_384"]["alive"][:]=[1,5]
    d["ramp_own"]["alive"][:]=[0,0]
    d["repeat_own"]["breeders"][:]=[0,2]
    x=stationary.effects(d)
    assert len(x)==10
    assert x["source"].tolist()==[1,0] and x["ramp"].tolist()==[0,-1]
    assert x["training"].tolist()==[0,4]


def test_stress_test_uses_long_window_and_replication_uses_fresh_starts():
    rows=records(moderate,screen.HEADER)
    moderate.validate(moderate.seeds(0),rows)
    rows[moderate.STAGES.index("last_start")][screen.HEADER.index("mutations")]="1"
    with pytest.raises(ValueError,match="mutation"):
        moderate.validate(moderate.seeds(0),rows)
    d={k:dict(alive=np.array([0,5]),breeders=np.array([0,6]))
       for k in payment.STAGES+moderate.STAGES}
    d["ongoing_long"]["breeders"][:]=[2,3]
    d["repeat_long"]["breeders"][:]=[3,2]
    d["ongoing"]["breeders"][:]=[8,0]
    d["repeat"]["breeders"][:]=[1,2]
    assert payment.effects(d)["continuing"].tolist()==[-1,1]
    assert moderate.effects(d)["continuing"].tolist()==[7,-2]
    assert len(payment.STAGES)==21 and len(moderate.STAGES)==20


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
    Genes demo{};
    auto& w=demo.copy[0];
    w[0]=-1;
    w[n]=1;
    w[1]=2;
    w[n+1]=-1;
    w[rec+2*n+2]=1;
    // Unit 0 uses only a difference. Unit 1 contains unequal opposing
    // coefficients. Unit 2 has only a recurrent contribution.
    Hidden prior{0,0,-1};
    assert((pair_update(demo,prior,2,5,own,true)==Hidden{1,-1,-1}));
    assert((pair_update(demo,prior,2,5,drop_opposed,true)==Hidden{0,-1,-1}));
    assert((pair_update(demo,prior,2,5,keep_opposed,true)==Hidden{1,1,-1}));
    assert((pair_update(demo,prior,2,5,flatten_food,true)==Hidden{0,1,-1}));
    assert((pair_update(demo,prior,2,5,flatten_food,false)==Hidden{1,-1,-1}));
    assert((pair_update(demo,prior,2,5,swap_pair,true)==Hidden{-1,1,-1}));
    assert((pair_update(demo,prior,2,5,immediate,true)==Hidden{1,-1,0}));
    assert(scale_energy(32,centered_pair)==0 && scale_energy(37,bin_pair)==0);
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
