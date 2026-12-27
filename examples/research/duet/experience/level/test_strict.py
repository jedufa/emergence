"""Small family-transfer and accounting regressions, restricted to old development seeds."""
from pathlib import Path
import subprocess

import pytest

if __package__:
    from . import strict
else:
    import strict


def test_replay_of_existing_family_and_transport_rule(tmp_path):
    source = tmp_path / "strict.cpp"
    source.write_text(r'''
#include "study.hpp"
using namespace levels;
int main() {
    const unsigned seed=1050000013;
    const WorldRisk risk(seed,8);
    for (bool use_strict:{false,true}) {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        auto ref=std::make_unique<State>(*z);
        Observer r{};
        Rig baseline{};
        for (int threshold:{128,224}) {
            r.run(*z,risk,128,threshold,8,change,intact,false,use_strict);
            baseline.play(*ref,risk,128,threshold,8,own,false,use_strict?0:1,false,
                          use_strict?4:0,use_strict?31:30,use_strict?Economy{30,true,15}:Economy{});
            assert(!std::memcmp(z->w.row,ref->w.row,kStateBytes));
            assert(z->m.births>0 && z->m.births==ref->m.births);
            assert(z->m.breeders==ref->m.breeders && z->m.mutations==ref->m.mutations);
            for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
                assert(z->agents[j].h==ref->agents[j].h);
                for (int h:{0,1})
                    assert(z->agents[j].g.copy[h]==ref->agents[j].g.copy[h]);
            }
        }
    }
}
''')
    exe = tmp_path / "strict"
    subprocess.run(strict.measure.screen.FLAGS + ["-I", Path(__file__).parent, source, "-o", exe], check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("ramp", [False, True])
def test_order_and_mutation_checks(ramp):
    order = strict.INTERMEDIATE if ramp else strict.STAGES
    rows = [["1050000013", "1060000019", "raw", k] + ["0"]*(len(strict.HEADER)-4) for k in order]
    strict.validate(0, "raw", rows, ramp)
    rows[order.index("224_own" if ramp else "own")][strict.HEADER.index("mutations")] = "1"
    with pytest.raises(ValueError, match="mutation"):
        strict.validate(0, "raw", rows, ramp)
