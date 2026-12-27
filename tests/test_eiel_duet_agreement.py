"""Independent checks for the temporal agreement task."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from examples.research.duet import compare, panel, recovery
from examples.research.duet.ramp import compare as ramp


def test_precommitted_cohorts_and_arms():
    keys=[study.seeds(i) for study in (recovery,ramp,compare) for i in range(study.N)]
    assert len({seed for key in keys for seed in key[:2]})==576
    assert len(compare.ORDER)==78==len(set(compare.ORDER))
    assert {k[0] for k in compare.ORDER if k[2]=="reset"}=={9}
    assert [len(compare.layout(a)) for a in compare.PROFILES]==[17,17,27,17]


def test_counts_by_origin_and_untouched_controls():
    d={k:{metric:np.zeros(3,dtype=int) for metric in ("breeders","any","mask9","alive")}
       for k in compare.ORDER}
    d[9,2,"probe"]["any"][:]=[123,0,1]
    d[9,2,"probe"]["mask9"][:]=[500,0,100]
    d[9,2,"reset_probe"]["any"][:]=[1,10,0]
    d[9,0,"probe"]["any"][:]=[8,0,55]
    d[9,2,"intact"]["breeders"][:]=[5,7,10]
    d[9,2,"b0"]["breeders"][:]=[2,9,0]
    d[9,2,"a1"]["breeders"][:]=[4,3,6]
    d[1,2,"probe"]["mask9"][:]=[260,0,2]
    d[12,2,"probe"]["mask9"][:]=[0,30,10]
    effects=compare.effects(d)
    assert len(effects)==11
    assert effects["exact_vs_ternary"].tolist()==[1,0,1]
    assert effects["exact_vs_reset"].tolist()==[0,-1,1]
    assert effects["exact_vs_free"].tolist()==[0,0,0]
    assert effects["joint_vs_best"]*panel.DEN==pytest.approx([240,-30,90])
    assert effects["timing"].tolist()==[1,-2,4]


@pytest.mark.parametrize("stage,field,value",[
    ("probe","any",1),("probe","widest",2402),("probe","bins",1),
    ("reset_probe","active",1),("cut_probe","decodes",1),("a1","mutations",1),
    ("reset","good",1),("intact","cost",0),("free","majority",1)])
def test_bad_probes_are_detected(stage,field,value):
    key=(*compare.seeds(0),9)
    rows=[]
    for cost,name in compare.layout(9):
        x={k:0 for k in compare.HEADER[7:]}
        if name.endswith("probe"):
            x.update(alive=256,widest=1,mask0=panel.DEN)
        rows.append(list(map(str,(*key,cost,name,*x.values()))))
    compare.validate(key,rows)
    rows[compare.layout(9).index((2,stage))][compare.HEADER.index(field)]=str(value)
    with pytest.raises(ValueError):
        compare.validate(key,rows)


@pytest.mark.skipif(not shutil.which("g++"),reason="requires C++20")
def test_reachable_proof_vs_constructed_fixture_and_older_information(tmp_path):
    base=Path(__file__).resolve().parents[1]/"examples/research/duet"
    code=tmp_path/"proof.cpp"
    code.write_text(r'''
#define DUET_ACTIVATION 8
#define DUET_UNITS 4
#include "exact.hpp"
int main() {
    using namespace duet;
    auto s=std::make_unique<State>(4321,Env{1,1,1,96});
    // A blank controller maps all four classes to one reachable state.
    Genes g{};
    auto states=endings(g,1,1,true);
    assert(states.size()==1 && states.begin()->second==15);
    // y0 stores A. y1=|old A + new B|. High rest bias cancels the
    // initial native urge to gather in the mismatched case.
    auto& w=g.copy[0];
    w[0]=1; w[n+1]=1; w[rec+n]=1; w[intercept+1]=1;
    w[out+5*n+1]=3;
    for (int j=0;j<kInitialPopulation;++j) {
        s->agents[j].g=g;
        for (int h:{0,1}) field<std::int8_t>(s->w.row,kPolicyAllelesOffset)[policy_allele_index(h,5,j)]=-22;
        express_genome(s->w.row,j);
    }
    const auto p=exact(*s);
    assert(p.decodes==256 && p.any==256 && p.all==256 && p.bins==1792);
    assert(probe(*s).masks[9]==28672);
    assert(exact(*s,false).decodes==0);
    s->env.map_b=-1;
    assert(exact(*s).decodes==256 && exact(*s).any==0);
    s->env.map_b=1;
    // The test is sensitive to loss of memory and loss of magnitude.
    for (int j=0;j<kInitialPopulation;++j) s->agents[j].g.copy[0][intercept+1]=0;
    assert(exact(*s).all==0);
}
''')
    subprocess.run(panel.FLAGS+["-I",base,code,"-o",tmp_path/"proof"],check=True)
    subprocess.run([tmp_path/"proof"],check=True,cwd=tmp_path)
