#include "experiment.hpp"
int main() {
    using namespace internal;
    const Sensor native_bins{8,32}, narrow{6,32};
    for (int i=1;i<=32767;++i) {
        assert(native_bins(i)==levels::level(i,centered));
        int bin=narrow(i);
        assert(6*bin<=i-32 && (bin==139 || 6*(bin+1)>i-32));
    }
    // A hand-specified ternary circuit is a test fixture only. It never
    // enters any experimental world.
    Agent a;
    a.g.copy[0][0]=a.g.copy[0][1]=1;
    a.g.copy[0][rec+n]=-1;
    const History h{};
    auto rises=[&](int first,int last) {
        return replay(a,h,native_bins,first,last,true)[1]>0;
    };
    auto cut_read=[&](int first,int last) {
        return replay(a,h,native_bins,first,last,false)[1]>0;
    };
    assert(order(rises,31,36,43)==1);
    assert(order(cut_read,31,36,43)==0);
    int exact[3]{};
    for (int mask=0;mask<512;++mask) {
        auto choice=[&](int i,int j) { return (mask>>(3*i+j))&1; };
        ++exact[1+order(choice,0,1,2)];
    }
    assert(exact[0]==2 && exact[1]==508 && exact[2]==2);

    // Check deterministic equality with the old strict loop including
    // mutation, newborn resets, the transfer boundary and score replay.
    constexpr unsigned seed=1050000013u,host=1060000019u;
    auto reference=std::make_unique<State>(seed,Env{1,1,1,96});
    auto test=std::make_unique<State>(*reference);
    Observer old{};
    Experiment current{native_bins,true};
    old.run(*reference,WorldRisk(seed,8),2400,224,8,centered,intact,false,true);
    current.run(*test,WorldRisk(seed,8),2400,224,31,8,intact,false);
    assert(std::memcmp(reference->w.row,test->w.row,kStateBytes)==0);
    assert(test->live()==226 && test->m.breeders==4304 && test->m.mutations==3994);
    for (auto op:{intact,cut,repeat,blank}) {
        auto u=transplant(*reference,host,entire);
        auto v=transplant(*test,host,entire);
        Observer first{};
        Experiment second{native_bins,true};
        const bool observed=op==intact || op==cut;
        for (int steps:{61,127}) {
            first.run(*u,WorldRisk(host,8),steps,384,0,centered,op,observed,true);
            second.run(*v,WorldRisk(host,8),steps,384,31,0,op,observed);
            assert(std::memcmp(u->w.row,v->w.row,kStateBytes)==0);
            assert(u->m.breeders==v->m.breeders && u->m.births==v->m.births);
            if (observed) assert(second.a.paired>0);
            for (int j=0;j<kCapacity;++j) if (v->w.alive(j)) {
                assert(u->agents[j].g.copy[0]==v->agents[j].g.copy[0]);
                assert(u->agents[j].g.copy[1]==v->agents[j].g.copy[1]);
                assert(u->agents[j].h==v->agents[j].h);
            }
        }
    }
}
