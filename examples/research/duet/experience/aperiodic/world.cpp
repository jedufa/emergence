// Irregular site hazards and a switch for the native tick parity input.
#include "../empty/trace.hpp"
using namespace launch;
using std::string;

namespace {
// Thresholds, rather than binary outcomes, persist across the rise in risk.
// The two-item cache advances through EVERY site tick, even absent a visitor.
struct Site {
    std::uint64_t next{};
    unsigned earlier{},latest{};
    unsigned threshold(unsigned seed,int site,std::uint64_t tick) {
        const auto end=tick+128;
        assert(next<=end+1);
        while (next<=end) {
            const unsigned v=counter_rng32({seed,1u},0x71d2a0u,site,next,0);
            const unsigned branch=v&31u;
            const auto value=next<2 || branch<4 ? ((v>>5)&1023u) :
                             branch==4 ? latest : earlier;
            earlier=latest;
            latest=value;
            ++next;
        }
        return latest;
    }
};
struct Irregular : Habitat {
    mutable Site sites[kSites]{};
    explicit Irregular(unsigned s) : Habitat(s,energy,2,1023,60) {}
    bool spoiled(int site,std::uint64_t tick,int risk) const {
        return sites[site].threshold(seed,site,tick)<unsigned(risk);
    }
};

// The inherited alleles, mutation sites and all other native features stay
// in place. Zero the 14th (zero-based) feature's coefficients after expression.
struct Birth : TraceBirth {
    bool clock;
    explicit Birth(bool enabled):TraceBirth(3),clock(enabled) {}
    void install(Arena& w,int j) const {
        if (clock) return;
        auto* packed=field<std::int32_t>(w.w.row,kExpressedPolicyOffset);
        for (int a=0;a<kActions;++a)
            packed[expressed_policy_index(a,3,j)]&=0xff00ffffu;
    }
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        TraceBirth::birth(w,j,e,key);
        install(w,j);
    }
    void audit(Arena& w) const {
        const auto* packed=field<std::int32_t>(w.w.row,kExpressedPolicyOffset);
        const auto* g=field<std::int8_t>(w.w.row,kPolicyAllelesOffset);
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j))
            for (int a=0;a<kActions;++a) for (int f=0;f<16;++f) {
                const int k=f*kActions+a;
                const int expected=(!clock && f==14) ? 0 :
                    midpoint_i8(g[policy_allele_index(0,k,j)],g[policy_allele_index(1,k,j)]);
                const auto word=std::uint32_t(packed[expressed_policy_index(a,f/4,j)]);
                assert(std::int8_t((word>>(8*(f%4)))&255u)==expected);
            }
    }
};

void episode(unsigned seed,bool enabled,bool solo) {
    auto z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    Birth trace(enabled);
    Irregular habitat(seed);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        assert(!z->genes[j].size() && !z->net[j].size());
        trace.install(*z,j);
    }
    trace.audit(*z);
    auto measure=[&](Arena& w,Birth& a,Irregular& env,const string& name,int part) {
        const bool source=name=="source";
        Test test;
        if (name=="short" || name=="zero") {
            test.keep=2;
            test.pad=name=="short";
        } else if (name=="third" || name=="fourth") {
            test.replace=name=="third" ? 3 : 4;
            test.from=test.replace-1;
        } else test.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const auto o=play(w,env,source ? 2400 : 3600,source ? 144 : 384,true,test,a);
        assert(start+o.ticks==w.w.header()[kNextAbsoluteTick]);
        assert(!o.active || start+o.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        assert(a.born==long(w.w.header()[kBirthCount]));
        a.audit(w);
        long empty=0,loci=0;
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            const auto& g=w.genes[j];
            empty+=g.size()==0;
            for (const auto& strand:g.copy) loci+=strand.bases.size();
        }
        std::cout << seed << ',' << (enabled ? "clock" : "masked") << ',' << name << ',' << part
                  << ',' << start << ',' << a.first_unit << ',' << a.first_path << ',' << a.first_needed
                  << ',' << a.born << ',' << a.empty_births << ',' << empty << ',' << loci;
        o.emit();
    };
    for (int i=1;i<=24;++i) measure(*z,trace,habitat,"source",i);
    if (!solo) for (string phase:{"short","zero","third","fourth"}) {
        if (enabled && phase!="short") continue;
        auto other=std::make_unique<Arena>(*z);
        auto h=trace;
        auto env=habitat;
        for (int i=1;i<=4;++i) measure(*other,h,env,phase,i);
    }
    for (int i=1;i<=4;++i) measure(*z,trace,habitat,"hard",i);
}
}

int main() {
    unsigned seed;
    string name;
    int solo;
    if (!(std::cin>>seed>>name>>solo) || (solo!=0 && solo!=1) ||
        (name!="masked" && name!="clock")) return 2;
    episode(seed,name=="clock",solo);
    return std::cout.flush() ? 0 : 1;
}
