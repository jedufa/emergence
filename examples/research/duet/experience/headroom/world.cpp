#include "operator.hpp"
using namespace headroom;
using std::string;

namespace {
// Before the first high-risk decision, hold the real surroundings
// and working history fixed except for a single sign.
void trace(Arena& z) {
    auto& w=z.w;
    const auto tick=w.header()[kNextAbsoluteTick];
    assert(tick==57600 || !z.live());
    const auto key=rng_tick_key(w.header(),tick);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,w.row,kStateBytes);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int s=0; s<kSites; ++s) (void)update_site(row,s,tick,key,memory::mask,nullptr,false);
    std::cerr<<"uid,age,width,depth,base";
    for (int lag=1; lag<=12; ++lag) std::cerr<<",sign"<<lag<<",other"<<lag;
    std::cerr<<'\n';
    for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        int score[kActions], val[128];
        net.scores(net.h.data(),z.env.gain,score);
        const int action=controller_action(row,j,memory::mask,key,0,score);
        const int depth=net.depth();
        std::cerr<<w.ids()[j]<<','<<h.age<<','<<net.size()<<','<<depth<<','<<action;
        h.replay(net,limit,val,128);
        assert(std::equal(net.h.begin(),net.h.end(),val));
        for (int lag=1; lag<=12; ++lag) {
            if (h.age<12) {
                std::cerr<<",0,-1";
                continue;
            }
            int sign=h.back(lag);
            assert(abs(sign)==1);
            h.replay(net,limit,val,128,lag,-sign);
            net.scores(val,z.env.gain,score);
            int other=controller_action(row,j,memory::mask,key,0,score);
            if (lag>depth) assert(other==action);
            std::cerr<<','<<sign<<','<<other;
        }
        std::cerr<<'\n';
    }
}
}

int main() {
    unsigned seed;
    string arm;
    int solo;
    if (!(std::cin>>seed>>arm>>solo) || (solo!=0 && solo!=1) ||
        (arm!="blank" && arm!="link" && arm!="move" && arm!="six")) return 2;
    const int cap=arm=="six" ? 6 : 12;
    const Growth mode=arm=="blank" ? Growth::blank : arm=="link" ? Growth::link_only : Growth::move;
    const Rule rule{0,cap,24,24,0,false,false,0};
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,rule,60,64);
    for (int j=0; j<kCapacity; ++j) if (z->w.alive(j)) {
        assert(z->net[j].size()==0 && z->genes[j].size()==0);
        assert(field<std::int16_t>(z->w.row,kEnergyOffset)[j]==30);
    }
    auto window=[&](Arena& w,const string& name,int part) {
        Test t;
        if (name=="repeat" || name=="zero") {
            t.keep=6;
            t.pad=name=="repeat";
        } else if (name=="recent" || name=="target" || name=="older") {
            t.replace=name=="recent" ? 6 : name=="target" ? 7 : 8;
            t.substitute=true;
        } else t.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const bool source=name=="source";
        Budget budget{mode};
        auto q=play(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t,budget);
        assert(budget.extended==q.changes.additions && !q.changes.point_changes);
        q.changes.point_changes=budget.changed;
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        if (cap==6) assert(!q.wide && !q.deep && !q.different);
        std::cout<<seed<<','<<arm<<','<<name<<','<<part<<','<<start<<','<<budget.proposals
                 <<','<<budget.applied<<','<<budget.linked<<','<<budget.moved;
        q.emit();
    };
    for (int i=1; i<=24; ++i) window(*z,"source",i);
    if (solo) trace(*z);
    if (!solo && cap==12) for (string name:{"repeat","zero","recent","target","older"}) {
        auto copy=std::make_unique<Arena>(*z);
        for (int i=1; i<=4; ++i) window(*copy,name,i);
    }
    for (int i=1; i<=4; ++i) window(*z,"hard",i);
    return std::cout.flush() && std::cerr.flush() ? 0 : 1;
}
