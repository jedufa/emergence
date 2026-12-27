// Read-only instruments for the temporary serial build made by extract.py.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <cassert>
namespace microscope {
constexpr unsigned seed=3710088572u, subject=204139;
constexpr int first=68380,last=68430;
alignas(64) std::uint8_t view[265472];
int actions[512],amount[512],scores[7],writes;
bool reading=false;
inline bool included(std::uint64_t t) { return first<=t && t<=last; }
}
#include "../upkeep/episode.hpp"

namespace {
using namespace upkeep;
static_assert(kStateBytes==sizeof(microscope::view) && kCapacity==512 && kActions==7 && kSites==1024);

template<class T>
void series(std::ostream& out,const T* values,int n) {
    out<<'[';
    for (int j=0;j<n;++j) {
        if (j) out<<',';
        out<<values[j];
    }
    out<<']';
}

struct Recorder : Bill {
    std::ostream& out;
    Habitat env{microscope::seed,interleaved,2,limit,60};
    int frame_count{},start_energy[kCapacity],width[kCapacity],depth[kCapacity];
    int history[3],working[3],focal;
    explicit Recorder(std::ostream& file) : Bill{32,false},out(file) {}

    void charge(Arena& z,uint2 key,int* scores) {
        auto& world=z.w;
        const auto tick=world.header()[kNextAbsoluteTick];
        if (microscope::included(tick)) {
            assert(!microscope::reading);
            focal=-1;
            for (int j=0;j<kCapacity;++j) if (world.alive(j)) {
                const auto& net=z.net[j];
                width[j]=net.size();
                depth[j]=net.depth();
                start_energy[j]=field<std::int16_t>(world.row,kEnergyOffset)[j];
                if (world.ids()[j]==microscope::subject) {
                    const auto& h=z.record[j];
                    assert(focal<0 && net.size()==3 && h.age>=3);
                    focal=j;
                    for (int i=0;i<3;++i) {
                        history[i]=h.back(3-i);
                        working[i]=net.h[i];
                    }
                    int replayed[3]{};
                    h.replay(net,limit,replayed,128);
                    assert(history[2]==start_energy[j] && std::equal(working,working+3,replayed));
                }
            }
        }
        Bill::charge(z,key,scores);
    }

    void after(Arena& z,std::uint64_t tick) {
        using namespace microscope;
        if (!included(tick)) return;
        auto& w=z.w;
        assert(!reading && writes==(focal<0 ? 0 : kActions));
        assert(tick==unsigned(first+frame_count) && w.header()[kNextAbsoluteTick]==tick+1);
        assert(field<std::uint64_t>(view,kHeaderOffset)[kNextAbsoluteTick]==tick);
        ++frame_count;
        const auto* food=field<std::uint16_t>(view,kResourceOffset);
        const auto* waste=field<std::uint16_t>(view,kWasteOffset);
        int bad[kSites],paid_by[kCapacity]{};
        for (int i=0;i<kSites;++i) bad[i]=env.spoiled(i,tick,384);

        out<<"{\"tick\":"<<tick<<",\"food\":";
        series(out,food,kSites);
        out<<",\"waste\":";
        series(out,waste,kSites);
        out<<",\"spoiled\":";
        series(out,bad,kSites);
        out<<",\"births\":[";
        int births=0,deaths=0,n=0;
        for (int j=0;j<kCapacity;++j) {
            const auto& e=w.events[kCapacity+j];
            if (e.event_kind==0) continue;
            assert(e.event_kind==2 && e.absolute_tick==tick && e.agent_id==w.ids()[j]);
            assert(w.alive(j) && w.positions()[j]==e.site_index);
            assert(field<std::int16_t>(w.row,kEnergyOffset)[j]==30);
            paid_by[z.by_id.at(e.parent_a_id)]+=15;
            paid_by[z.by_id.at(e.parent_b_id)]+=15;
            if (births++) out<<',';
            out<<'['<<e.agent_id<<','<<e.site_index<<','<<e.parent_a_id<<','<<e.parent_b_id
               <<','<<z.net[j].size()<<']';
        }
        out<<"],\"deaths\":[";
        for (int j=0;j<kCapacity;++j) {
            const auto& e=w.events[j];
            if (!e.event_kind) continue;
            assert(e.event_kind==1 && e.absolute_tick==tick);
            if (deaths++) out<<',';
            out<<'['<<e.agent_id<<','<<e.site_index<<']';
        }
        out<<"],\"agents\":[";
        const auto* traits=field<std::int16_t>(view,kExpressedTraitOffset);
        for (int j=0;j<kCapacity;++j) if (is_alive(field<std::uint32_t>(view,kAliveWordsOffset),j)) {
            const auto uid=field<std::uint64_t>(view,kAgentIdOffset)[j];
            const auto p=field<std::uint16_t>(view,kPositionOffset)[j];
            const int age=field<std::uint16_t>(view,kAgeOffset)[j];
            const auto health=field<std::int16_t>(view,kHealthOffset)[j];
            const auto a=actions[j];
            const bool died=w.events[j].event_kind==1;
            const auto end=died ? w.events[j].site_index : w.positions()[j];
            const auto e0=field<std::int16_t>(view,kEnergyOffset)[j];
#ifdef UPKEEP_DIRECT
            assert(e0==start_energy[j]);
#else
            assert(e0+fee[j]==start_energy[j]);
#endif
            assert(field<std::uint16_t>(view,kOccupancyOffset)[p]==j);
            assert(a>=0 && a<7 && (p==end || movement_target(p,a)==end));
            const int harvest=std::min(int(food[p]),4+(abs(int(traits[expressed_trait_index(2,j)]))&3));
            assert(amount[j]==(a==5 ? (bad[p] ? -harvest : harvest) : 0));
            if (a==5) assert(food[p]-harvest==field<std::uint16_t>(w.row,kResourceOffset)[p]);
            if (n++) out<<',';
            out<<'['<<uid<<','<<p<<','<<start_energy[j]<<','<<age<<','<<width[j]<<','
               <<a<<','<<int(fee[j])<<','<<amount[j]<<','<<end<<',';
            if (died) {
                assert(w.events[j].agent_id==uid && !paid_by[j]);
                out<<"null";
            } else {
                assert(w.alive(j) && w.ids()[j]==uid);
                const int cost=a>=1 && a<=4 ? movement_debit(w.row,j,nullptr) : 0;
                const int balance=field<std::int16_t>(w.row,kEnergyOffset)[j];
                assert(balance==clamp_i16(start_energy[j]-fee[j]-(a!=0)-cost+amount[j])-paid_by[j]);
                out<<balance;
            }
            out<<','<<health<<','<<depth[j]<<']';
        }
        assert(n+births-deaths==z.live() && w.count==births+deaths);
        out<<"],\"focus\":";
        if (focal<0) out<<"null";
        else {
            assert(actions[focal]==std::max_element(scores,scores+kActions)-scores);
            out<<"{\"history\":";
            series(out,history,3);
            out<<",\"state\":";
            series(out,working,3);
            out<<",\"scores\":";
            series(out,scores,kActions);
            out<<'}';
        }
        out<<"}\n";
    }
};
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    std::ofstream out(argv[1]);
    if (!out) return 2;
    constexpr auto s=microscope::seed;
    auto z=create(s,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    Recorder screen(out);
    for (int i=1;i<=24;++i) record_window(s,"own32",*z,screen,screen.env,"source",i);
    for (int i=1;i<=4;++i) record_window(s,"own32",*z,screen,screen.env,"hard",i);
    assert(screen.frame_count==microscope::last-microscope::first+1);
    return out.flush() && std::cout.flush() ? 0 : 1;
}
