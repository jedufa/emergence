// Instrument only the disposable historical CPU build.
#include "../../../experience/duplication/recurrence/experiment.cpp"

namespace {
struct Levels {
    std::uint64_t uid{};
    int shortest{}, longest{};
};

struct Pedigree : Loop {
    Levels member[kCapacity]{};
    std::ofstream parents,edges,cohorts;
    std::uint32_t before[kCapacity/32]{};
    long points{},growths{},triggers{};

    explicit Pedigree(const std::string& base)
        :Loop(base+".prefix"),parents(base+".parents",std::ios::binary),
         edges(base+".edges",std::ios::binary),cohorts(base+".cohorts") {
        static_assert(kInitialPopulation==256 && kLinkedLoci==128 && kCapacity==512);
        for (int j=0;j<kInitialPopulation;++j) member[j].uid=j+1;
    }

    void charge(Arena& z,uint2 key,int* scores) {
        // If everybody dies, this roster is the last living cohort.
        std::copy_n(field<std::uint32_t>(z.w.row,kAliveWordsOffset),kCapacity/32,before);
        Loop::charge(z,key,scores);
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Loop::birth(z,j,e,key);
        const auto step=z.w.header()[kNextAbsoluteTick];
        const int a=z.by_id.at(e.parent_a_id), b=z.by_id.at(e.parent_b_id);
        assert(a!=j && b!=j && a!=b && member[a].uid==e.parent_a_id && member[b].uid==e.parent_b_id);
        member[j]={e.agent_id,1+std::min(member[a].shortest,member[b].shortest),
                              1+std::max(member[a].longest,member[b].longest)};
        const std::uint64_t ids[]{step,std::uint64_t(j),e.agent_id,e.parent_a_id,e.parent_b_id};
        bytes(parents,ids,5);

        // Count threshold hits on each native copy, including clipped mutations.
        int hits[2]{};
        if (!frozen) for (int k=0;k<kLinkedLoci;++k) {
            const auto v=child_mutation_draws(key,e.agent_id,k);
            hits[0]+=(v.x&0xffffu)<kMutationThresholdV2;
            hits[1]+=(v.y&0xffffu)<kMutationThresholdV2;
        }
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int i=0;i<2;++i) {
            auto donor=z.genes[i ? b : a].copy[(bits>>i)&1u];
            const auto& child=z.genes[j].copy[i];
            // Use a private copy to count even changed sites subsequently deleted.
            const int changed=frozen ? 0 : donor.mutate(key,e.agent_id,i,z.rule.point);
            const int shared=length(std::min(donor.size,child.size));
            assert(std::equal(donor.bases.begin(),donor.bases.begin()+shared,child.bases.begin()));
            const std::uint8_t edge[]{std::uint8_t(donor.size),std::uint8_t(child.size),
                                      std::uint8_t(changed),std::uint8_t(hits[i])};
            bytes(edges,edge,4);
            points+=changed;
            growths+=child.size>donor.size;
            triggers+=hits[i];
        }
    }

    void sample(Arena& z,const char* label,std::uint64_t tick,bool last=false) {
        const auto* head=z.w.header();
        assert(head[kNextAbsoluteTick]==tick+last && head[kMutationCount]==std::uint64_t(triggers));
        int live=0;
        for (int j=0;j<kCapacity;++j) live+=last ? is_alive(before,j) : z.w.alive(j);
        assert(last ? !z.live() && live>0 : live==z.live());
        cohorts<<label<<' '<<tick<<' '<<live<<' '<<head[kBirthCount]<<' '<<eligible<<' '
               <<triggers<<' '<<points<<' '<<growths<<'\n';
        for (int j=0;j<kCapacity;++j) if (last ? is_alive(before,j) : z.w.alive(j)) {
            const auto& x=member[j];
            if (last) {
                const auto& death=z.w.events[j];
                assert(death.event_kind==1 && death.agent_id==x.uid && death.absolute_tick==tick);
            } else assert(x.uid==z.w.ids()[j]);
            cohorts<<x.uid<<' '<<x.shortest<<' '<<x.longest<<'\n';
        }
    }

    void after(Arena& z,std::uint64_t tick) {
        Loop::after(z,tick);
        if (!z.live()) {
            // No births are possible on the transition to zero. Verify every
            // pre-transition occupant against its death record.
            sample(z,"last",tick,true);
            sample(z,"loss",tick+1);
        } else if (tick+1==512) sample(z,"opening",tick+1);
        else if (tick+1==57600) sample(z,"entry",tick+1);
        else if (tick+1==72000) sample(z,"endpoint",tick+1);
    }
};
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    const unsigned seed=std::stoul(argv[1]);
    const std::string base=argv[2];
    diagonal::enabled=true;
    gate::duration=2400;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto& z=*model;
    initialize(z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto observer=std::make_unique<Pedigree>(base);
    auto& w=*observer;
    w.pool=true;
    w.mode=1;
    w.sample(z,"founders",0);
    Test test;
    test.inspect=true;
    long ticks=0,decisions=0,births=0,paid=0,points=0,growths=0;
    for (int i=0;i<24;++i) {
        w.q={};
        const auto c=play(z,env,2400,144,true,test,w);
        assert(w.closed && c.checks==w.q.audited);
        ticks+=c.ticks; decisions+=c.decisions; births+=c.births; paid+=w.q.paid;
        points+=c.changes.point_changes; growths+=c.changes.additions;
    }
    assert(points==w.points && growths==w.growths);
    keep_state(z,base+".entry");
    w.pool=false;
    w.frozen=true;
    w.q={};
    const auto mutation=z.w.header()[kMutationCount];
    const auto c=play(z,env,14400,384,false,Test{},w);
    assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
    keep_state(z,base+".normal");
    w.parents.close(); w.edges.close(); w.cohorts.close();
    assert(w.parents && w.edges && w.cohorts);
    for (auto v:{ticks,decisions,births,paid,w.checks,c.ticks,c.decisions,c.births,w.q.paid,
                 c.active,points,growths,w.eligible}) std::cout<<v<<' ';
    std::cout<<'\n';
}
