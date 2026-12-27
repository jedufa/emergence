"""Synthetic graph, validation and comparison tests. No study trajectories."""
from pathlib import Path
import subprocess

import pytest

from examples.research.duet.experience.rescue import rescue


def empty_block():
    key=rescue.keys(0,True)
    prior=[list(map(str,(*key[:2],8,8,k))) for k in rescue.REPLAY]
    rows=list(prior)
    for name in rescue.ARMS:
        rows.append(["R",*map(str,key),name,*["0"]*(len(rescue.HEADER)-4)])
    control=dict.fromkeys(rescue.run.BASE,"0")
    control["available"]="0"
    return key,rows,(prior,control)


def test_empty_origins_count_and_no_refounding():
    key,rows,expected=empty_block()
    x=rescue.validate(key,rows,expected)
    assert all(v["alive"]==0 for v in x.values())
    effects=rescue.effects([x])
    assert len(effects)==20 and all(a.tolist()==[0] for a in effects.values())
    rows[-1][1+rescue.HEADER.index("total")]="30"
    with pytest.raises(ValueError,match="starting census"):
        rescue.validate(key,rows,expected)


def test_cannot_dismiss_failed_pause_match():
    key,rows,expected=empty_block()
    expected[1]["births"]="1"
    with pytest.raises(ValueError,match="pause"):
        rescue.validate(key,rows,expected)


def test_direction_and_hidden_harm():
    def block():
        return {k:dict(alive=0,breeders=0) for k in rescue.ARMS}
    a,b=block(),block()
    a["paired"].update(alive=1,breeders=13)
    b["tiles"].update(alive=8,breeders=15)
    effects=rescue.effects([a,b])
    assert effects["paired_minus_tiles_survival"].tolist()==[1,-1]
    assert effects["paired_minus_tiles_breeders"].tolist()==[13,-15]


def test_positions_reserves_and_deadlines(tmp_path):
    source=tmp_path/"interventions.cpp"
    source.write_text(r'''
#include "place.hpp"
int main() {
    constexpr unsigned seed=1060000019u;
    auto fresh=std::make_unique<World>(seed);
    WorldRisk risk(seed,8);
    for (int count : {0,1,2,3,5,45,128,255,256,257,411,511,512}) for (int sex_shift : {0,1}) {
        auto start=std::make_unique<World>(*fresh);
        auto& w=*start;
        w.header()[kNextAbsoluteTick]=1800;
        w.header()[kActiveCount]=count;
        auto* flags=field<std::uint32_t>(w.row,kAliveWordsOffset);
        auto* occ=field<std::uint16_t>(w.row,kOccupancyOffset);
        std::fill_n(flags,kCapacity/32,0);
        std::fill_n(occ,kSites,kEmpty);
        for (int j=0;j<count;++j) {
            flags[j/32] |= 1u<<(j%32);
            w.positions()[j]=j*31%kSites;
            occ[w.positions()[j]]=j;
            w.ids()[j]=j+1;
            field<std::int16_t>(w.row,kEnergyOffset)[j]=30+j%91;
            field<std::int16_t>(w.row,kExpressedTraitOffset)[expressed_trait_index(0,j)] =
                sex_shift && j%3 ? -1 : 1;
        }
        field<std::uint16_t>(w.row,kEedImpactOffset)[1]=22;
        field<std::uint16_t>(w.row,kEedPendingOffset)[2]=3;
        field<std::uint16_t>(w.row,kWasteOffset)[3]=18;
        Snapshot base(w,risk);
        Placement layout(w,1060002198u);
        std::vector<int> sites;
        for (auto k : {unchanged,translate,scatter,tiles,paired,clear_damage,
                       fresh_sites,redistribute,supplement,paired_clear}) {
            auto alt=std::make_unique<World>(w);
            layout.apply(*alt,*fresh,k);
            Snapshot x(*alt,risk);
            assert(x.alive==count && x.negative==base.negative);
            assert(x.total==base.total+(k==supplement ? 30*count : 0));
            assert(!std::memcmp(alt->row+kHealthOffset,w.row+kHealthOffset,kStateBytes-kHealthOffset));
            if (k==translate) {
                assert(x.ready==base.ready && x.edges==base.edges && x.opposite==base.opposite);
                for (int j=0;j<count;++j) assert(alt->positions()[j]!=w.positions()[j]);
            }
            if (k==tiles) sites=x.occupied;
            if (k==paired || k==paired_clear) {
                assert(sites==x.occupied);
                assert(x.opposite>=std::min(base.negative,count-base.negative));
            }
            if (k==redistribute && count) {
                auto* energy=field<std::int16_t>(alt->row,kEnergyOffset);
                auto [low,high]=std::minmax_element(energy,energy+count);
                assert(*high-*low<=1);
            }
            if (k==clear_damage || k==fresh_sites || k==paired_clear)
                assert(!x.impact && !x.pending && !x.waste);
            if (k==fresh_sites && count) {
                auto* due=field<std::uint64_t>(alt->row,kWdlDueOffset);
                for (int j=0;j<kSites;++j) assert(due[j]==(j%97==0 ? 1801u+j%3 : 0u));
                assert(alt->header()[kWdlDueCount]==11);
            }
        }
    }
}
''')
    exe=tmp_path/"interventions"
    subprocess.run(rescue.run.moderate.screen.FLAGS+["-I",Path(__file__).parent,source,"-o",exe],check=True)
    subprocess.run([exe],check=True)
