"""Small deterministic tests. No moderate or fresh assay hosts are simulated."""
import csv
from pathlib import Path
import subprocess

import numpy as np
import pytest

if __package__:
    from . import run, score
else:
    import run
    import score


def test_factorial_scale_and_origin_pairing():
    n = np.asarray([3,5,0])
    a = n+[2,4,0]
    b = n+[-2,-3,0]
    both = n+[10,-1,0]
    effects = score.factorial(dict(zip(run.ARMS,(n,a,b,both))))
    assert effects["native"].tolist()==[7,3,0]
    assert effects["circuit"].tolist()==[3,-4,0]
    assert effects["interaction"].tolist()==[10,-2,0]


def extinct_origin():
    seed,host,assay = run.keys(0,True)
    prior = []
    for name in run.REPLAY:
        d = dict.fromkeys(run.moderate.screen.HEADER,0)
        d.update(seed=seed,host=host,length=8,mu=8,stage=name)
        if name.endswith("_start"):
            d.update(ticks=1,decisions=256,prev_zero=256)
        prior.append(list(map(str,d.values())))
    data = prior.copy()
    for arm,stop in [("start",0)]+[(r,t) for r in run.ARMS for t in run.STOPS]:
        d = dict.fromkeys(run.WHEAD,0)
        d.update(seed=seed,host=host,arm=arm,stop=stop,clock=int(stop>0))
        if not stop:
            d.update(start_alive=256,alive=256,uptake4=256)
        if stop==1800:
            d.update(start_alive=256,ticks=1,decisions=256)
        data.append(["W",*map(str,d.values())])
        if stop and stop not in run.TRANSFERS:
            continue
        for mode in (("own","flat","pause") if stop in run.FOLLOW else ("own","flat")):
            d = dict.fromkeys(run.AHEAD,0)
            d.update(seed=seed,host=host,arm=arm,stop=stop,mode=mode,
                     receiver=host if mode=="pause" else assay)
            if not stop:
                d.update(available=256,ticks=1,decisions=256)
            data.append(["A",*map(str,d.values())])
    return data, prior


def test_no_activity_or_measurement_after_extinction():
    data, prior = extinct_origin()
    _,w,a = run.validate(data,run.keys(0,True),prior)
    assert w["both",36000]["clock"]==1
    assert a["native",14400,"own"]["available"]==0
    effects=score.effects([w],[a])
    assert len(effects)==19 and all(x.tolist()==[0] for x in effects.values())
    assert score.summarize([w["both",7200]])["probe_response"]==""
    assert score.summarize([w["both",7200]])["live_response"]==""
    target = next(row for row in data if row[0]=="A" and row[3:5]==["both","7200"])
    target[1+run.AHEAD.index("available")]="256"
    with pytest.raises(ValueError,match="wrong donor"):
        run.validate(data,run.keys(0,True),prior)


def test_wrong_counter_in_duplicate_early_window():
    data, prior = extinct_origin()
    target = next(row for row in data if row[0]=="W" and row[3:5]==["neither","1800"])
    target[1+run.WHEAD.index("decisions")]="255"
    with pytest.raises(ValueError,match="disagrees"):
        run.validate(data,run.keys(0,True),prior)


def test_neither_pause_matches_actual_continuation():
    data, prior = extinct_origin()
    for row in data:
        if row[3:5] != ["neither","1800"] or row[0] not in ("W","A"):
            continue
        if row[0]=="W":
            for k,v in dict(alive=1,clock=1800,ticks=1800,uptake4=1).items():
                row[1+run.WHEAD.index(k)]=str(v)
        else:
            for k,v in dict(available=1,decisions=1,ticks=1).items():
                row[1+run.AHEAD.index(k)]=str(v)
    for row in data:
        if row[0]=="W" and row[3]=="neither" and int(row[4])>=7200:
            row[1+run.WHEAD.index("clock")]="1801"
            if row[4]=="7200":
                for k,v in dict(start_alive=1,ticks=1,decisions=1).items():
                    row[1+run.WHEAD.index(k)]=str(v)
    for row in prior:
        if row[4]=="intact_start":
            row[5]="1"
            row[9]="1800"
        if row[4]=="intact":
            row[9]=row[10]="1"
    run.validate(data,run.keys(0,True),prior)
    target=next(r for r in data if r[0]=="A" and r[3]=="neither" and r[7]=="pause")
    target[1+run.AHEAD.index("bad_sites")]="1"
    with pytest.raises(ValueError,match="in-place"):
        run.validate(data,run.keys(0,True),prior)


def test_measurement_boundary_preserves_dynamics(tmp_path):
    source=tmp_path/"check.cpp"
    source.write_text(r'''
#define main unused_erosion_main
#include "study.cpp"
#undef main
void agree(State& a, State& b) {
    assert(!std::memcmp(a.w.row,b.w.row,kStateBytes));
    for (int j=0;j<kCapacity;++j) {
        const auto& x=a.agents[j];
        const auto& y=b.agents[j];
        assert(x.h==y.h);
        for (int h:{0,1}) assert(x.g.copy[h]==y.g.copy[h]);
    }
}
int main() {
    constexpr unsigned key=1060000019u;
    auto initial=std::make_unique<State>(key,Env{1,1,1,96});
    for (auto& a : initial->agents) {
        a.g.copy[0][0]=-1;
        a.g.copy[0][3]=1;
        a.g.copy[0][out+5*n]=1;
    }
    WorldRisk risk(key,8);
    for (int regime=0;regime<4;++regime) {
        auto z=std::make_unique<State>(*initial);
        auto s=std::make_unique<State>(*initial);
        auto probe=std::make_unique<CommonProbe>(key);
        auto f=std::make_unique<Follow>(), g=std::make_unique<Follow>();
        Newborns full,first,last;
        f->window(*z,risk,240,regime,*probe,full);
        g->window(*s,risk,93,regime,*probe,first);
        g->window(*s,risk,147,regime,*probe,last);
        agree(*z,*s);
        assert(full.sampled>0 && full.sampled==first.sampled+last.sampled);
        assert(full.before==first.before+last.before && full.after==first.after+last.after);
        assert((z->w.header()[kMutationCount]>0)==bool(regime&1));
        assert((z->m.mutations>0)==bool(regime&2));
        if (regime!=2) {
            auto oracle=std::make_unique<State>(*initial);
            Rig rig{};
            rig.play(*oracle,risk,240,384,regime&2 ? 8:0,own,regime==0,0,false,4,60,budget,centered_pair);
            agree(*z,*oracle);
        }
    }
}
''')
    exe=tmp_path/"check"
    subprocess.run(run.moderate.screen.FLAGS+["-I",Path(__file__).parent,source,"-o",exe],check=True)
    subprocess.run([exe],check=True)
