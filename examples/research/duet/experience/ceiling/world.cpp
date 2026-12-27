// Double the selectable chromosome length in the alternating-energy study.
#include "../growth/field.hpp"
using namespace growth;
using std::string;

namespace {
// Read-only count, at a completed window, of hypothetical next decisions
// changed by withholding all but six balances. Rebuild the pre-action sites.
struct Census {
    long over{},deep{},silent{},old{},repeat{},zero{},both{},scores{};
    explicit Census(Arena& z) {
        auto& w=z.w;
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,w.row,kStateBytes);
        const auto tick=w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(w.header(),tick);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        for (int s=0;s<kSites;++s) (void)update_site(row,s,tick,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            const auto& g=z.genes[j];
            const auto& c=z.net[j];
            const auto& h=z.record[j];
            const int d=c.depth();
            over+=c.size()>6;
            deep+=d>6;
            for (const auto& pair:g.silent) silent+=std::max(pair[0],pair[1])>6;
            if (h.age<=6 || c.size()<=6) continue;
            ++old;
            int vals[128],actual[kActions],alt[kActions];
            h.replay(c,limit,vals,128);
            assert(std::equal(c.h.begin(),c.h.end(),vals));
            c.scores(c.h.data(),z.env.gain,actual);
            const int action=controller_action(row,j,memory::mask,key,0,actual);
            bool changed[2];
            for (int pad:{0,1}) {
                h.replay(c,limit,vals,6,0,0,pad);
                c.scores(vals,z.env.gain,alt);
                changed[pad]=controller_action(row,j,memory::mask,key,0,alt)!=action;
                if (d<=6) assert(!changed[pad]);
                if (pad) scores+=!std::equal(actual,actual+kActions,alt);
            }
            repeat+=changed[1];
            zero+=changed[0];
            both+=changed[0] && changed[1];
        }
    }
    void emit() const {
        for (long x:{over,deep,silent,old,repeat,zero,both,scores}) std::cout << ',' << x;
    }
};
}

int main() {
    unsigned seed;
    int solo;
    if (!(std::cin>>seed>>solo) || (solo!=0 && solo!=1)) return 2;
    const Habitat env(seed,interleaved,2,1023,60);
    auto z=std::make_unique<Arena>(seed,Rule{1,12,24,24,8,false,false},60,64);
    auto window=[&](Arena& w,const string& name,int part) {
        Test t;
        if (name=="repeat" || name=="short") {
            t.pad=true;
            t.keep=name=="short" ? 2 : 6;
        } else if (name=="zero") t.keep=6;
        else t.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const bool source=name=="source";
        auto q=run(w,env,source ? 2400 : 3600,source ? 144 : 384,true,t);
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        std::cout << seed << ',' << name << ',' << part << ',' << start;
        Census(w).emit();
        q.emit();
    };
    for (int i=1;i<=24;++i) window(*z,"source",i);
    if (!solo) for (string name:{"short","repeat","zero"}) {
        auto alt=std::make_unique<Arena>(*z);
        for (int i=1;i<=4;++i) window(*alt,name,i);
    }
    for (int i=1;i<=4;++i) window(*z,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
