"""Mechanism and accounting checks with synthetic data or old development keys."""
from pathlib import Path
import subprocess

import pytest

from examples.research.duet.experience.reversal import build, study, score


def empty():
    return dict.fromkeys(study.WH[6:],0)


def flat_panel():
    p={}
    for path in study.PATHS:
        for i in range(1,study.EPOCHS+1):
            p[path,i]=empty()
        if path in study.FORKS:
            for c in "AB":
                for mode in ("intact","same"):
                    p[path,c,mode]=empty()
    return p


def test_response_pools_samples_and_keeps_missing():
    a,b=empty(),empty()
    a.update(prefer=60,matched=100)
    b.update(avoid=60,matched=200)
    assert score.response([a,b])==0
    assert score.response([])==0
    assert score.motor(empty())==0
    x=score.outcomes(flat_panel())
    assert len(x)==30 and x["sequence"]==x["cutA_viable"]==x["cutB_viable"]==-.5
    assert all(v in (0,-.5) for v in x.values())


def test_sustained_requires_adjacent_and_terminal():
    p=flat_panel()
    def assign(path,i):
        x=p[path,i]
        x.update(alive=1,matched=100)
        x["prefer" if path[-1]=="A" else "avoid"]=5
    for i in (1,3):
        assign("AB",i)
    assert score.timing(p,"AB")==""
    assign("AB",4)
    assert score.timing(p,"AB")==4*study.WINDOW
    assert score.outcomes(p)["sequence"]==-.5
    for path in ("A","AB","ABA"):
        for i in (14,15):
            assign(path,i)
    assert score.outcomes(p)["sequence"]==.5
    p["AB",15]["matched"]=99
    assert score.outcomes(p)["sequence"]==-.5


def test_sign_and_economic_orientation():
    p=flat_panel()
    p["AB",15].update(alive=10,negative=7,positive=2,avoid=30,matched=100)
    p["AA","A","intact"]["breeders"]=12
    p["AB","A","intact"]["breeders"]=4
    p["AB","B","intact"]["breeders"]=5
    p["AA","B","intact"]["breeders"]=7
    p["AA","A","same"]["breeders"]=6
    out=score.outcomes(p)
    assert out["live_negative_AB"]==.3 and out["motor_first_switch"]==.5
    assert out["advantage_A_first"]==8 and out["advantage_B_first"]==-2
    assert out["advantage_mean_first"]==3 and out["advantage_extra_first"]==0
    assert out["history_AA"]==6 and out["history_AB"]==5


def test_homolog_polarity_and_transmissions():
    copy="3"*22
    g=list(copy)
    for index,value in ((0,"4"),(1,"4"),(3,"4"),(6,"2"),(19,"4")):
        g[index]=value
    assert study.orientation(copy,"".join(g))==(1,1)
    g[19]="2"
    assert study.orientation("".join(g),copy)==(1,-1)
    with pytest.raises(ValueError):
        study.orientation(copy+"7",copy)
    record=["C","1","A","9","1","1","1","5","".join(g),"2","1","2","0",copy]
    before=dict.fromkeys((1,2),(copy,copy))
    last=dict(alive=1,difference=1,positive=0,negative=1)
    assert study.census(iter([record]),1,"A",before,last)[9]==("".join(g),copy)
    for pos,bad in ((4,"3"),(5,"2"),(6,"0"),(7,"4"),(7,"6")):
        broken=record[:]
        broken[pos]=bad
        with pytest.raises(ValueError):
            study.census(iter([broken]),1,"A",before,last)


def test_sampling_bounds_and_missing_branches():
    head=["W","1","2","A","0","B","intact"]
    row=head+["0"]*(len(study.WH)-6)
    assert study.read_window(row,(1,2),"A",0,"B","intact",0)==empty()
    for col in ("alive","births","mutations","checked","matched","inexact","risk","prefer"):
        bad=row[:]
        bad[1+study.WH.index(col)]="1"
        with pytest.raises(ValueError):
            study.read_window(bad,(1,2),"A",0,"B","intact",0)
    with pytest.raises(ValueError):
        study.validate((1,2),"")
    with pytest.raises(ValueError):
        study.keys(study.N,False)


def test_mechanism_and_timing_in_serial_reference(tmp_path):
    source=tmp_path/"replay.cpp"
    source.write_text('#define REVERSAL_TEST\n#include "'+str(Path(build.HERE)/"experiment.cpp")+'"\n'+r'''
int main() {
    constexpr unsigned seed=1050000013u;
    for (int k:{4,5,6,8,10}) for (int site=0;site<kSites;site+=5) {
        for (int t:{0,32,23968,24000,47968,48000}) {
            int nA=0,nB=0;
            const Season a{seed,true},b{seed,false};
            for (int j=0;j<32;++j) {
                nA+=a.bad(site,t+j,k);
                nB+=b.bad(site,t+j,k);
                assert(!b.bad(site,t+j,k) || !b.bad(site,t+(j+1)%32,k));
            }
            assert(nA==k && nB==k);
        }
    }

    auto z=std::make_unique<Source>(seed);
    auto ordinary=std::make_unique<State>(*z);
    Run r(ranked),control(ranked);
    const Season a{seed,true},b{seed,false};
    z->mark(true);
    r.play(*z,a,320,5,8,60,normal,true);
    auto copy=std::make_unique<Source>(*z);
    auto history=std::make_unique<Run>(r);
    const auto first=r.q.decisions;
    r.play(*z,a,320,5,8,60,normal,true);
    control.play(*ordinary,a,640,5,8,60,normal,false);
    assert(r.q.decisions+first==control.q.decisions);
    assert(!std::memcmp(z->w.row,ordinary->w.row,kStateBytes));
    assert(z->live() && z->m.births);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& g=z->agents[j].g;
        const auto& replica=ordinary->agents[j].g;
        assert(g.copy[0]==replica.copy[0] && g.copy[1]==replica.copy[1]);
        assert(z->agents[j].h==ordinary->agents[j].h);
        for (const auto& strand:z->map[j]) assert(strand.id>=1 && strand.id<=256);
    }
    history->play(*copy,b,320,5,8,60,normal,true);
    assert(copy->w.header()[kNextAbsoluteTick]==640);
    assert(copy->live() && history->q.checked && history->q.matched);
    assert(std::memcmp(copy->w.row,z->w.row,kStateBytes));
    auto host=transplant(*copy,1060000019u,entire);
    at_thirty(*host,false);
    auto* balance=field<std::int16_t>(host->w.row,kEnergyOffset);
    assert(host->live()==256);
    for (int j=0;j<kCapacity;++j) if (host->w.alive(j)) {
        assert(balance[j]==30 && host->agents[j].h==Hidden{});
    }
}
''')
    exe=build.build(tmp_path,source)
    subprocess.run([exe],check=True)


def test_audit_matches_algebra_and_rejects_bad_tags():
    from examples.research.duet.experience.reversal import audit
    rng=audit.np.random.default_rng(31192)
    for a,b in rng.integers(0,7,(500,2,22)):
        copies=tuple("".join(map(str,h)) for h in (a,b))
        assert audit.direction(*copies)==study.orientation(*copies)
    x="3"*22
    r=dict(path="A",id=9,prior0=1,side0=0,steps0=1,edits0=0,copy0=x,
           prior1=2,side1=1,steps1=1,edits1=1,copy1="4"+x[1:])
    bank=dict.fromkeys((1,2),[(x,())]*2)
    last=dict(alive=1,difference=0,positive=0,negative=0)
    _,stats=audit.chromosome_records([r],"A",bank,last)
    assert stats["represented"]==stats["steps"]==2
    assert stats["unchanged"]==stats["edits"]==1
    r["edits1"]=0
    with pytest.raises(ValueError):
        audit.chromosome_records([r],"A",bank,last)


def test_turnover_at_capacity_and_matched_harvest():
    from examples.research.duet.experience.reversal import describe
    p=flat_panel()
    for path in ("AA","AB"):
        for c in "AB":
            p[path,c,"intact"].update(alive=512,births=1024,decisions=2400*500,
                                      ticks=2400,gathers=900,risky=90,earned=10000)
    p["AA","A","intact"].update(births=900,earned=12000)
    p["AB","B","intact"].update(births=900,earned=12000)
    r=describe.transfer("AA","A","intact",[p])
    assert r["deaths"]==644 and r["capacity"]==1 and r["occupancy"]==500
    assert r["spoiled_attempts"]==.1
    for c in "AB":
        x=describe.matched_harvest("AA","AB",c,"intact",[p])
        assert x["wins"]==1 and x["home"][-1]==c
    empty=describe.transfer("AA","A","intact",[flat_panel()])
    assert not empty["deaths"] and not empty["capacity"]
