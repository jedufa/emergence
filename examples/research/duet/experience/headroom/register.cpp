#include "register.hpp"
using namespace headroom;
using std::string;

namespace {
// Equal eligibility for all twelve sign flips. Also check each hidden
// value directly against the corresponding sign in the working history.
void trace(Arena& z,unsigned seed,const string& arm) {
    auto& w=z.w;
    const auto tick=w.header()[kNextAbsoluteTick];
    assert(tick==57600 || !z.live());
    const auto key=rng_tick_key(w.header(),tick);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,w.row,kStateBytes);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int i=0; i<kSites; ++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
    int eligible=0,changed[12]{},favors[12]{},avoids[12]{};
    for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        const int first=sgn(z.genes[j].get(input(0)));
        for (int i=0; i<net.size(); ++i)
            assert(net.h[i]==(i<h.age ? first*h.back(i+1) : 0));
        if (h.age<12) continue;
        ++eligible;
        int score[kActions];
        net.scores(net.h.data(),z.env.gain,score);
        const int action=controller_action(row,j,memory::mask,key,0,score);
        const int depth=net.depth();
        for (int i=0; i<12; ++i) {
            int alt[kActions],val[128];
            h.replay(net,limit,val,128,i+1,-h.back(i+1));
            for (int u=0; u<net.size(); ++u)
                assert(val[u]==(u==i ? -1 : 1)*net.h[u]);
            net.scores(val,z.env.gain,alt);
            const int other=controller_action(row,j,memory::mask,key,0,alt);
            if (i>=depth || (i>=6 && arm!="register")) assert(other==action);
            changed[i]+=action!=other;
            const bool positive=(h.back(i+1)>0 ? action : other)==5;
            const bool negative=(h.back(i+1)<0 ? action : other)==5;
            favors[i]+=positive && !negative;
            avoids[i]+=negative && !positive;
        }
    }
    for (int i=0; i<12; ++i)
        std::cerr<<seed<<','<<arm<<','<<i+1<<','<<eligible<<','<<changed[i]<<','
                 <<favors[i]<<','<<avoids[i]<<'\n';
}
}

int main() {
    unsigned seed;
    string arm;
    int solo;
    if (!(std::cin>>seed>>arm>>solo) || (solo!=0 && solo!=1) ||
        (arm!="register" && arm!="muted" && arm!="limited")) return 2;
    const int cap=arm=="limited" ? 6 : 12;
    const Rule rule{0,cap,24,24,0,false,false,0};
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,rule,60,64);
    for (int j=0; j<kCapacity; ++j) if (z->w.alive(j)) {
        assert(z->net[j].size()==0 && z->genes[j].size()==0);
        assert(field<std::int16_t>(z->w.row,kEnergyOffset)[j]==30);
    }
    auto window=[&](Arena& w,Sites& sites,const string& name,int part) {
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
        Register r(sites,env,arm=="muted");
        auto q=play(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t,r);
        assert(r.extended==q.changes.additions && !q.changes.point_changes);
        q.changes.point_changes=r.changed;
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        if (arm!="register") assert(!q.deep && !q.different);
        std::cout<<seed<<','<<arm<<','<<name<<','<<part;
        r.audit.emit();
        std::cout<<','<<start<<','<<r.proposals<<','<<r.applied<<','<<r.linked<<','<<r.moved;
        q.emit();
    };
    Sites sites;
    for (int i=1; i<=24; ++i) window(*z,sites,"source",i);
    trace(*z,seed,arm);
    if (!solo && arm=="register") for (string name:{"repeat","zero","recent","target","older"}) {
        auto copy=std::make_unique<Arena>(*z);
        auto detached=sites;
        for (int i=1; i<=4; ++i) window(*copy,detached,name,i);
    }
    for (int i=1; i<=4; ++i) window(*z,sites,"hard",i);
    return std::cout.flush() && std::cerr.flush() ? 0 : 1;
}
