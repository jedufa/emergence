// One optional heritable multiplier on the native intercept feature.
#include "../empty/trace.hpp"
using namespace launch;

namespace {
constexpr int options[]{0,1,2,4,8,16,32,64};
struct Mark {
    std::uint64_t child{},tick{},a{},b{};
    int gain=32;
};

struct Record : TraceBirth {
    unsigned seed;
    int rate;  // -1 replays a single departure with transmission disabled
    Mark first;
    std::array<int,kCapacity> values{};
    bool hit=false;
    Record(unsigned seed,int rate,Mark mark): TraceBirth(2),seed(seed),rate(rate),first(mark) {
        values.fill(32);
    }
    int constant(int j) const { return values[j]; }

    void check(Arena& w,int j) const {
        int adjustment[kActions]{};
        adjust_constant(w.w.row,j,values[j],adjustment);
        const auto* genes=field<std::int8_t>(w.w.row,kPolicyAllelesOffset);
        for (int action=0;action<kActions;++action) {
            const int a=genes[policy_allele_index(0,action,j)];
            const int b=genes[policy_allele_index(1,action,j)];
            const int midpoint=(a+b)/2;
            assert(midpoint*32+adjustment[action]==midpoint*values[j]);
        }
        if (w.w.ids()[j]<=kInitialPopulation) assert(values[j]==32);
    }

    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        TraceBirth::birth(w,j,e,key);
        const auto child=e.agent_id,a=e.parent_a_id,b=e.parent_b_id;
        const auto tick=w.w.header()[kNextAbsoluteTick];
        const auto draw=counter_rng4x32(key,0x71d131u,child,0,0);
        const auto donor=draw.x&1u ? b : a;
        const auto source=w.by_id.at(donor);
        assert(w.w.alive(source) && w.w.ids()[source]==donor && j!=source);
        const int proposal=options[draw.z&7u];
        const int roll=int(draw.y&1023u);
        int gain=32;
        if (rate<0) {
            if (child==first.child) {
                assert(tick==first.tick && a==first.a && b==first.b);
                assert(roll<512 && proposal==first.gain && proposal!=32);
                gain=first.gain;
                hit=true;
            }
        } else {
            gain=roll<rate ? proposal : values[source];
            if (gain!=32 && (!first.child || tick<first.tick ||
                    (tick==first.tick && child<first.child))) first={child,tick,a,b,gain};
        }
        values[j]=gain;
        check(w,j);
        std::cout << "E," << seed << ',' << rate << ',' << tick << ',' << child << ',' << a << ',' << b
                  << ',' << donor << ',' << roll << ',' << proposal << ',' << gain << '\n';
    }
};

Mark run(unsigned seed,int rate,Mark mark={}) {
    const Rule rule{0,6,24,24,8,false,false,0};
    auto z=create(seed,bare,false,false,rule);  // Checks all founder state bytes.
    Record trace(seed,rate,mark);
    for (int j=0;j<kInitialPopulation;++j) {
        trace.check(*z,j);
        assert(z->genes[j].size()==0 && z->net[j].h.empty());
    }
    const Habitat env(seed,energy,1,1023,60);
    auto q=play(*z,env,2400,144,true,Test{},trace);
    if (rate<0) assert(mark.child && trace.hit);
    assert(z->w.header()[kBirthCount]==unsigned(trace.born));
    long empty=0,loci=0,nondefault=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& g=z->genes[j];
        empty+=g.size()==0;
        for (const auto& strand:g.copy) loci+=strand.bases.size();
        nondefault+=trace.constant(j)!=32;
    }
    std::cout << "W," << seed << ',' << rate << ',' << nondefault
              << ',' << trace.first_unit << ',' << trace.first_path << ',' << trace.first_needed
              << ',' << trace.born << ',' << trace.empty_births << ',' << empty << ',' << loci
              << ',' << trace.first_tick << ',' << trace.first_parent_birth << ',' << trace.longest;
    q.emit();
    return trace.first;
}
}

int main() {
    unsigned seed;
    while (std::cin>>seed) {
        run(seed,0);
        run(seed,16);
        const auto first=run(seed,512);
        if (first.child) run(seed,-1,first);
        std::cout.flush();
    }
    return std::cin.eof() && std::cout ? 0 : 1;
}
