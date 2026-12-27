"""Stage the treatment on a temporary host kernel using exact one-occurrence edits."""
from pathlib import Path
from examples.research.duet.experience.gate import build as base
from examples.research.duet.experience.gate.build import edit

HERE=Path(__file__).resolve().parent


def kernel(s):
    s=edit(s,"struct Audit {",(HERE/"allocate.hpp").read_text()+"\nstruct Audit {")
    s=edit(s,"if (a.active+int(a.born.size())<capacity) a.born.push_back", "a.born.push_back")
    s=edit(s,"    return a;\n}\n\nstatic int partner_site",
           "    ordered_subset(a.born,born,capacity-a.active);\n    return a;\n}\n\nstatic int partner_site")
    s=edit(s,"    gate_start(row,action_get,minimum_energy,tick);",
           "    ration::r.tick=tick;\n    gate_start(row,action_get,minimum_energy,tick);")
    s=edit(s,"    while (gate.left > 0) {",
           "    ration_seats(ids,age,slot_plans,site_winner_slots);\n    while (gate.left > 0) {")
    return edit(s,"        gate.accepted(leader,parent_b,site);",
                "        ration::r.t.age+=age[leader];\n        gate.accepted(leader,parent_b,site);")


def world(s):
    s=edit(s,'#include "flow.hpp"','#include "flow.hpp"\n#include "../priority/counters.hpp"')
    s=edit(s,"record!=0 && record!=1","record<0 || record>3")
    s=edit(s,"    tape=record==1;", """    tape=record==1;
    ration::r.seed=s.seed;
    ration::r.mode=record>1 ? record-1 : 0;""")
    s=edit(s,"        f.reset();","""        f.reset();
        ration::r.active=mild ? ration::r.mode : 0;
        ration::r.t={};""")
    return edit(s,"        write_bytes(z.w.row,kStateBytes);","""        const auto& v=ration::r.t;
        assert(v.seats==c.births && v.replaced<=v.scarce);
        if (!ration::r.active) assert(!v.replaced && v.native_age==v.age);
        if (ration::r.mode) {
            std::cout<<ration::r.mode<<',';
            v.emit();
        }
        write_bytes(z.w.row,kStateBytes);""")


def compile_world(work):
    src=base.prepare(work)
    cu=work/base.NATIVE/"full_evolution_v2.cu"
    cu.write_text(kernel(cu.read_text()))
    src.write_text(world(src.read_text()))
    return base.build(work,source=src)
