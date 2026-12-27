// Four mutation regimes with an uninterrupted native trajectory. The source
// and fresh transfer assays use the original Rig. Long follows separate its
// two mutation switches, with observations that never write to controller state.
#include "census.hpp"

namespace {
constexpr int checkpoints[]={1800,7200,10800,14400,18000,21600,25200,28800,32400,36000};
constexpr const char* names[]={"neither","native","circuit","both"};

struct Follow : Rig {
    std::uint64_t native_count{};
    alignas(64) std::uint8_t shadow[kStateBytes];

    int paired_action(const State& z,int j,uint2 key,std::uint64_t mask) {
        const auto& a=z.agents[j];
        const int e=field<std::int16_t>(shadow,kEnergyOffset)[j];
        unsigned options=0;
        int expected=-1;
        for (int i : {0,1}) {
            const int d=i ? 1 : -1;
            const Hidden h=a.g.next(before[j],e-d*distance[j]-32,e-32);
            int adjustments[kActions];
            a.g.scores(h,z.env.gain,adjustments);
            const int choice=controller_action(shadow,j,mask,key,0,adjustments);
            if (prev[j]==d) {
                assert(h==a.h);
                expected=choice;
            }
            options|=unsigned(choice==5)<<i;
        }
        ++audit.paired;
        audit.up+=options==2;
        audit.down+=options==1;
        audit.both+=options==3;
        audit.neither+=options==0;
        assert(expected>=0);
        return expected;
    }

    void window(State& z,const WorldRisk& risk,int steps,int regime,
                CommonProbe& probe,Newborns& newborns) {
        const bool native=regime&1, circuit=regime&2;
        const auto mask=native ? active_laws : (active_laws & ~kMutation);
        // Only measurement counters and cohort flags start over. The same
        // world, individual memories and previous transition samples persist.
        z.reset();
        m={};
        audit={};
        auto& w=z.w;
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto prior_mutations=w.header()[kMutationCount];
        const auto prior_births=w.header()[kBirthCount];
        int actions[kCapacity], intake[kCapacity], score[kCapacity*kActions];
        std::uint8_t spoiled[kSites]{};
        int old[kCapacity],site[kCapacity],expected[kCapacity];
        std::uint64_t uid[kCapacity];
        bool gained[kCapacity]{};
        for (int k=0;k<steps && z.live();++k) {
            const auto tick=w.header()[kNextAbsoluteTick];
            ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),4);
            const auto key=rng_tick_key(w.header(),tick);
            ++m.t;
            m.decisions+=z.live();
            for (int j=0;j<kCapacity;++j) {
                site[j]=-1;
                if (!w.alive(j)) continue;
                uid[j]=w.ids()[j];
                old[j]=e[j];
                site[j]=w.positions()[j];
                const auto& a=z.agents[j];
                a.g.scores(a.h,z.env.gain,score+j*kActions);
                spoiled[site[j]]=risk.bad(site[j],tick,384);
                m.bad_sites+=spoiled[site[j]];
                ++m.previous[1+prev[j]];
            }
            const bool check=tick%19==7;
            if (check) {
                std::memcpy(shadow,w.row,kStateBytes);
                for (int s=0;s<kSites;++s) (void)update_site(shadow,s,tick,key,mask,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (site[j]>=0 && sampled[j])
                    expected[j]=paired_action(z,j,key,mask);
            }
            advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
                w.events,kEventRowsPerTick,&w.count,1,mask,60,nullptr,spoiled,actions,score,intake);
            assert(!w.header()[kStatus] && w.header()[kNextAbsoluteTick]==tick+1);
            assert(w.header()[kActiveCount]+w.header()[kDeathCount]==kInitialPopulation+w.header()[kBirthCount]);
            for (int j=0;j<kCapacity;++j) {
                const auto& birth=w.events[kCapacity+j];
                if (birth.event_kind!=2) continue;
                for (auto id : {birth.parent_a_id,birth.parent_b_id}) {
                    int parent=z.by_id.at(id);
                    assert(w.alive(parent) && w.ids()[parent]==id && actions[parent]==0);
                    assert(e[parent]>=30 && e[parent]<=32767-15);
                    e[parent]+=15;
                    if (z.agents[parent].born) assert(gained[parent]);
                }
            }
            z.by_id.resize(w.header()[kNextAgentId]);
            for (int j=0;j<kCapacity;++j) {
                if (site[j]>=0) {
                    if (check && sampled[j]) {
                        assert(expected[j]==actions[j]);
                        ++audit.checked;
                    }
                    if (actions[j]==5) {
                        ++m.gathers;
                        m.risky_attempts+=spoiled[site[j]];
                        ++m.after[1+prev[j]];
                    }
                    if (intake[j]) assert(actions[j]==5 && (intake[j]<0)==bool(spoiled[site[j]]));
                    if (intake[j]>0) { m.positive+=intake[j]; ++z.m.good; }
                    if (intake[j]<0) { m.negative-=intake[j]; ++z.m.bad; }
                    if (w.alive(j) && w.ids()[j]==uid[j]) {
                        const int delta=(e[j]>old[j])-(e[j]<old[j]);
                        if (intake[j]>0 && delta>0) gained[j]=true;
                        auto& a=z.agents[j];
                        distance[j]=std::abs(int(e[j])-old[j]);
                        sampled[j]=intake[j] && delta && e[j]-distance[j]>=1 && e[j]+distance[j]<=32767;
                        if (sampled[j]) before[j]=a.h;
                        prev[j]=delta;
                        a.h=pair_update(a.g,a.h,old[j]-32,e[j]-32,own,intake[j]!=0);
                    }
                }
                const auto& event=w.events[kCapacity+j];
                if (event.event_kind==2) {
                    z.birth(j,event,key,circuit ? 8 : 0);
                    newborns.sample(z,j,event,key,probe,native,circuit);
                    sampled[j]=gained[j]=false;
                    prev[j]=0;
                    assert(e[j]==60);
                    e[j]=30;
                }
            }
        }
        native_count=w.header()[kMutationCount]-prior_mutations;
        assert(native || !native_count);
        assert(circuit || !z.m.mutations);
        assert(audit.checked==audit.paired);
        assert(long(w.header()[kBirthCount]-prior_births)==z.m.births);
    }
};

void metrics(State& z,const Rig& rig) {
    const auto& m=rig.m;
    for (long x : {long(z.live()),z.m.births,z.m.breeders,z.m.mutations,m.t,m.decisions,
                  m.bad_sites,m.gathers,m.risky_attempts,z.m.good,z.m.bad,m.positive,m.negative})
        std::cout << ',' << x;
}

struct Study : Reporter {
    unsigned assay_host;

    void assay(State& donor,int stop,const char* name) const {
        // A missing donor remains missing. Do not generate an independent
        // replacement success. Use the same host and draw stream at all stops.
        auto garden=transplant(donor,assay_host,entire);
        const int steps=stop==1800 ? 5400 : 3600;
        auto measure=[&](State& state,unsigned key,int mode,const char* label) {
            std::cout << "A," << seed << ',' << host << ',' << name << ',' << stop
                      << ',' << key << ',' << donor.live() << ',' << label;
            if (donor.live()) {
                auto p=std::make_unique<State>(state);
                const auto initial=p->w.header()[kMutationCount];
                Rig r{};
                r.play(*p,WorldRisk(key,8),steps,384,0,mode,true,0,false,4,60,budget,centered_pair);
                assert(p->w.header()[kMutationCount]==initial);
                metrics(*p,r);
            } else {
                for (int i=0;i<13;++i) std::cout << ",0";
            }
            std::cout << '\n';
        };
        measure(*garden,assay_host,own,"own");
        measure(*garden,assay_host,last_only,"flat");
        if (stop && stop!=36000) measure(donor,host,own,"pause");
    }

    void run() const {
        WorldRisk risk(seed,length),recipient(host,length);
        auto source=std::make_unique<State>(seed,Env{1,1,1,96});
        Rig training{};
        for (int phase=1;phase<=6;++phase) {
            training.play(*source,risk,2400,224,mu,own,false,0,false,4,31,budget,centered_pair);
            record(*source,training,std::to_string(phase).c_str());
        }
        auto garden=transplant(*source,host,entire);
        auto probe=std::make_unique<CommonProbe>(host);
        assay(*garden,0,"start");
        std::cout << "W," << seed << ',' << host << ",start,0,0,256";
        metrics(*garden,Rig{});
        std::cout << ",0";
        Audit{}.emit();
        Newborns{}.emit();
        census(*garden,*probe);
        std::cout << '\n';
        for (int regime=0;regime<4;++regime) {
            auto z=std::make_unique<State>(*garden);
            auto rig=std::make_unique<Follow>();
            int previous=0;
            for (int stop : checkpoints) {
                const int start_alive=z->live();
                Newborns newborns;
                rig->window(*z,recipient,stop-previous,regime,*probe,newborns);
                previous=stop;
                if (stop<=7200 && (regime==0 || regime==3)) {
                    std::string label=regime==0 ? "intact" : "ongoing";
                    if (stop==1800) label+="_start";
                    record(*z,*rig,label.c_str());
                }
                std::cout << "W," << seed << ',' << host << ',' << names[regime] << ',' << stop
                          << ',' << z->w.header()[kNextAbsoluteTick] << ',' << start_alive;
                metrics(*z,*rig);
                std::cout << ',' << rig->native_count;
                rig->audit.emit();
                newborns.emit();
                census(*z,*probe);
                std::cout << '\n';
                if (stop==1800 || stop==7200 || stop==14400 || stop==36000)
                    assay(*z,stop,names[regime]);
            }
        }
    }
};
}
int main() {
    Study s{};
    s.length=8; s.mu=8;
    if (!(std::cin>>s.seed>>s.host>>s.assay_host)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
