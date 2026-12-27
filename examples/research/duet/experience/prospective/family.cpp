// Follow the first selected pre-shock child and check each observed
// action against an independent one-step kernel on the same state.
#define PROSPECTIVE_TEST
#include "panel.cpp"

namespace {
struct Family {
    Habitat env;
    int target,step,probe,choice;
    int slot=-1,seen{},children{},actual=-1;
    Circuit option[6];
    std::unique_ptr<State> shadow;
    bool pending=false;
    Family(unsigned seed,int agent,int when,int test,int pick)
        :env(seed,energy,1,1023,60),target(agent),step(when),probe(test),choice(pick),
         shadow(std::make_unique<State>(seed,Env{1,1,1,96})) {}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        children+=e.parent_a_id==unsigned(target) || e.parent_b_id==unsigned(target);
        if (e.agent_id!=unsigned(target)) return;
        assert(!seen++ && e.absolute_tick+1==unsigned(step) && !z.record[j].age);
        slot=j;
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        actual=2*int(bits&1u)+int((bits>>1)&1u);
        const auto& p=z.genes[z.by_id.at(e.parent_a_id)];
        const auto& q=z.genes[z.by_id.at(e.parent_b_id)];
        auto& g=z.genes[j];
        assert(g.copy[0].bases==p.copy[actual/2].bases && g.copy[1].bases==q.copy[actual%2].bases);
        option[4].express(p,false);
        option[5].express(q,false);
        for (int i=0;i<4;++i) {
            Pair alt;
            alt.copy[0]=p.copy[i/2];
            alt.copy[1]=q.copy[i%2];
            option[i].express(alt,false);
        }
        if (actual==choice) {
            for (int i=0;i<6;++i) {
                const int score=battery(z,j,key,option[i],true);
                assert((score>0)==(i==choice));
                std::cout << "battery," << i << ',' << score << '\n';
            }
            for (int side:{0,1}) for (int copy:{0,1}) {
                const auto& s=(side ? q : p).copy[copy];
                std::cout << "strand," << side << ',' << (side?e.parent_b_id:e.parent_a_id)
                          << ',' << copy << ',' << s.size;
                for (auto v:s.bases) std::cout << ',' << int(v);
                std::cout << '\n';
            }
        } else {
            g.copy[0]=p.copy[choice/2];
            g.copy[1]=q.copy[choice%2];
            z.net[j].express(g,false);
        }
    }

    void assay(Arena& z,int observed) {
        const auto& h=z.record[slot];
        assert(h.age>=2 && h.sites[(h.age-1)%2]==z.w.positions()[slot]);
        const int intake=h.amounts[(h.age-1)%2];
        assert(std::abs(intake)>1 && h.back(2)+intake-1==h.back(1));
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(z.w.header(),tick);
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
        for (int i=0;i<6;++i) {
            const auto& c=option[i];
            for (int sign:{1,-1}) {
                const int prior=h.back(1)+1-sign*std::abs(intake);
                int val[128],score[kActions];
                h.replay(c,limit,val,128,2,prior);
                c.scores(val,z.env.gain,score);
                const int selected=controller_action(row,slot,memory::mask,key,0,score);
                if (i==choice && prior==h.back(2)) assert(selected==observed);
                std::cout << "assay," << i << ',' << sign << ',' << prior << ',' << h.back(1)
                          << ',' << score[0] << ',' << score[5] << ',' << selected;
                for (int m=0;m<c.size();++m) std::cout << ',' << val[m];
                std::cout << '\n';
            }
        }
        std::cout << "history";
        for (int lag=std::min(h.age,6);lag>=1;--lag) std::cout << ',' << h.back(lag);
        std::cout << '\n';
    }

    void after(Arena& z,std::uint64_t t) {
        auto& w=shadow->w;
        if (pending) assert(!std::memcmp(z.w.row,w.row,kStateBytes));
        pending=false;
        if (!seen || !z.w.alive(slot) || z.w.ids()[slot]!=unsigned(target) || t+1==horizon) return;
        const auto tick=z.w.header()[kNextAbsoluteTick];
        assert(t+1==tick && tick==unsigned(step+z.record[slot].age));
        std::memcpy(w.row,z.w.row,kStateBytes);
        shadow->reset();
        ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),4);
        int score[kCapacity*kActions]{},actions[kCapacity]{},intake[kCapacity]{};
        std::uint8_t poison[kSites]{};
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            const auto& c=z.net[j];
            c.scores(c.h.data(),z.env.gain,score+j*kActions);
            const auto site=w.positions()[j];
            poison[site]=env.spoiled(site,tick,tick<rise ? 144 : 384);
        }
        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
            w.events,kEventRowsPerTick,&w.count,1,memory::mask,60,nullptr,
            poison,actions,score,intake);
        levels::split_fee(*shadow,actions);
        pending=true;
        const int before=field<std::int16_t>(z.w.row,kEnergyOffset)[slot];
        const int remaining=w.alive(slot) && w.ids()[slot]==unsigned(target) ?
            field<std::int16_t>(w.row,kEnergyOffset)[slot] : 0;
        std::cout << "choice," << choice << ',' << tick+1 << ',' << z.w.positions()[slot]
                  << ',' << before << ',' << actions[slot] << ',' << intake[slot]
                  << ',' << remaining << '\n';
        if (tick+1==unsigned(probe) && actual==choice) assay(z,actions[slot]);
    }
};
}

int main() {
    unsigned seed;
    int target,step,probe;
    if (!(std::cin>>seed>>target>>step>>probe) || target<=256 || step<1 ||
        step>rise || probe<step+3 || probe>rise) return 2;
    auto prefix=create(seed,forager,true,true,rule);
    const Habitat env(seed,energy,1,1023,60);
    Test test;
    test.inspect=true;
    const int whole=(step-1)/2400;
    for (int part=1;part<=whole;++part) {
        auto q=run(*prefix,env,2400,144,true,test);
        std::cout << "window,-1," << part;
        q.emit();
    }
    for (int i=0;i<4;++i) {
        auto z=std::make_unique<Arena>(*prefix);
        Family view(seed,target,step,probe,i);
        for (int part=whole+1;part<=28;++part) {
            auto q=play(*z,env,part<=24 ? 2400 : 3600,part<=24 ? 144 : 384,true,test,view);
            std::cout << "window," << i << ',' << part;
            q.emit();
        }
        assert(!view.pending && view.seen==1);
        std::cout << "outcome," << i << ',' << view.actual << ',' << view.children
                  << ',' << z->w.header()[kNextAbsoluteTick] << ',' << z->live() << '\n';
    }
    return std::cout.flush() ? 0 : 1;
}
