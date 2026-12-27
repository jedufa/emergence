// Bit-for-bit regression against the previous fixed-width transition.
// Use two live implementations, not a transcription of archived counters.
#include "field.hpp"
#include "../memory/acquisition.hpp"
using namespace growth;
namespace {
void compare(Arena& current,State& prior) {
    auto& a=current.w;
    auto& b=prior.w;
    assert(!std::memcmp(a.row,b.row,kStateBytes));
    assert(current.m.births==prior.m.births && current.m.breeders==prior.m.breeders);
    assert(current.tally.point_changes==prior.m.mutations);
    for (int j=0;j<kCapacity;++j) if (a.alive(j)) {
        auto& original=prior.agents[j];
        const auto& g=current.genes[j];
        assert(g.size()==2);
        for (int h:{0,1}) for (int k=0;k<loci;++k)
            assert(g.copy[h].read(legacy(k))==original.g.copy[h][k]);
        for (int k=0;k<n;++k) assert(current.net[j].h[k]==original.h[k]);
    }
}
}
int main() {
    unsigned seed;
    int count,cut;
    if (!(std::cin>>seed>>count>>cut) || count<1 || count>28 || cut<0 || cut>1) return 2;
    auto a=std::make_unique<Arena>(seed,Rule{2,2,0,0,8,true,false},60,64);
    auto b=std::make_unique<State>(seed,Env{1,1,1,96});
    auto* genes=field<std::int8_t>(b->w.row,kPolicyAllelesOffset);
    for (int j=0;j<kCapacity;++j) if (b->w.alive(j)) {
        field<std::int16_t>(b->w.row,kEnergyOffset)[j]=30;
        for (int h:{0,1}) genes[policy_allele_index(h,5,j)]=-8;
        express_genome(b->w.row,j);
    }
    const Habitat env(seed,energy,1,1023,60);
    Run r(cfg);
    compare(*a,*b);
    int completed=0;
    for (int i=1;i<=count && a->live();++i) {
        const int ticks=i<=24 ? 2400 : 3600;
        const int risk=i<=24 ? 144 : 384;
        // The old experiment first enables its observer at the shock.
        // On the first two decisions it cannot yet rewrite a pair. Our
        // new treatment has the full pre-shock record from the outset.
        // Align the earlier experiment here, without changing either study.
        const bool start_cut=cut && i==25;
        if (start_cut) {
            run(*a,env,2,risk);
            r.play(*b,env.ordinary,2,risk,8,60,duplicate);
            compare(*a,*b);
        }
        const int remaining=ticks-(start_cut ? 2 : 0);
        Test test;
        if (cut && i>24) {
            test.keep=1;
            test.pad=true;
        } else test.inspect=true;
        auto q=run(*a,env,remaining,risk,true,test);
        r.play(*b,env.ordinary,remaining,risk,8,60,cut && i>24 ? duplicate : normal);
        compare(*a,*b);
        assert(q.ticks==r.q.ticks && q.decisions==r.q.decisions && q.earned==r.q.earned);
        assert(q.lost==r.q.lost && q.risk==r.q.risk && q.gathers==r.q.gathers);
        assert(q.good==r.q.good && q.bad==r.q.bad);
        ++completed;
    }
    std::cout << seed << ' ' << cut << ' ' << completed << ' '
              << a->w.header()[kNextAbsoluteTick] << ' ' << a->live() << '\n';
}
