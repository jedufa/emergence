// CPU comparator. Opening observer hooks are added only in a temporary tree.
#include <cstdint>
#include <vector>
#include <array>
namespace establish {
    int threshold=60;
    void death(std::uint64_t id,bool energy,bool health,bool age);
    template<class Get> void mating(const std::uint8_t*,std::uint64_t,Get,const int*,int);
}
#include "../world.cpp"

namespace establish {
struct Life {
    int born{},depth{},stage{},children{},peak{};
    int cause{},overlap{};
    bool attempted{},moved{},gathered{},gained{},lost_food{},only_rest=true;
};

struct Panel {
    std::vector<Life> lives=std::vector<Life>(kInitialPopulation+1);
    std::uint64_t ids[kCapacity]{};
    int sites[kCapacity]{};
    long tail[6]{};
    long eligible54{},eligible54_ticks{},first54{},below60_births{},first_below60{};
    long first_birth{},last_birth{},last_early{},one{},two{},via_gather{},generation{};
    long early_births{},early_all_gather{},early_all_rest{},late_births{},late_parent{};
    long after_founders{},first_closed{},first_both{};
    long death_count{},mating_checks{};
    int population_stage{};
};
Panel panel;

void death(std::uint64_t id,bool energy,bool health,bool age) {
    auto& life=panel.lives.at(id);
    assert(!life.cause && (energy || health || age));
    life.cause=energy ? 1 : health ? 2 : 3;
    life.overlap=int(energy)+int(health)+int(age)>1;
    ++panel.death_count;
}

template<class Get>
void mating(const std::uint8_t* row,std::uint64_t tick,Get get,const int* choice,int minimum) {
    assert(threshold==minimum && tick==std::uint64_t(panel.mating_checks));
    ++panel.mating_checks;
    const auto* energy=field<std::int16_t>(row,kEnergyOffset);
    const auto* live=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
    const auto* pos=field<std::uint16_t>(row,kPositionOffset);
    const auto* occupied=field<std::uint16_t>(row,kOccupancyOffset);
    const auto* ids=field<std::uint64_t>(row,kAgentIdOffset);
    auto sex=[&](int j){return traits[expressed_trait_index(0,j)]<0;};
    int sexes[2]{},ready[2]{};
    bool adjacent=false,eligible=false,near=false;
    for (int j=0;j<kCapacity;++j) if (is_alive(live,j)) {
        const int e=energy[j];
        const bool funded=e>=minimum;
        assert(e==gate::ready[j] && ids[j]==panel.ids[j] && get(j)==gate::action[j]);
        const int g=sex(j);
        ++sexes[g];
        ready[g]+=funded;
        auto& self=panel.lives[ids[j]];
        assert(!self.cause);
        self.peak=std::max(self.peak,e);
        self.moved|=pos[j]!=panel.sites[j];
        if (e<(tick<512 ? 54 : minimum)) continue;
        int best=int(funded);
        for (int d=1;d<=4;++d) {
            const int k=occupied[movement_target(pos[j],d)];
            if (k==kEmpty || sex(k)==g) continue;
            const bool pass=gate::allowed(get(j),tick) && gate::allowed(get(k),tick);
            if (tick<512 && j<k && pass && energy[k]>=54 && (e<60 || energy[k]<60)) {
                ++panel.eligible54;
                near=true;
                if (!panel.first54) panel.first54=tick+1;
            }
            if (!funded) continue;
            best=std::max(best,2);
            if (energy[k]<minimum) continue;
            best=std::max(best,3);
            adjacent=true;
            if (!pass) continue;
            best=std::max(best,4);
            eligible=true;
            if (choice[j]==k && choice[k]==j) best=5;
        }
        self.stage=std::max(self.stage,best);
    }
    panel.eligible54_ticks+=near;
    panel.population_stage=!sexes[0] && !sexes[1] ? 0 :
        !sexes[0] || !sexes[1] ? 1 : !ready[0] || !ready[1] ? 2 :
        !adjacent ? 3 : !eligible ? 4 : 5;
}

struct Early : Spare {
    using Spare::Spare;
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            panel.ids[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
            panel.sites[j]=z.w.positions()[j];
        }
        Spare::charge(z,key,scores);
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto step=z.w.header()[kNextAbsoluteTick];
        const auto a=e.parent_a_id,b=e.parent_b_id;
        assert(panel.lives.size()==e.agent_id);
        Life infant;
        infant.born=int(step);
        int gathers=0,low=0,late=0;
        for (auto uid:{a,b}) {
            const int p=z.by_id.at(uid);
            auto& x=panel.lives.at(uid);
            assert(panel.ids[p]==uid && x.stage>=5 && !x.cause && x.born<int(step));
            x.stage=6;
            ++x.children;
            infant.depth=std::max(infant.depth,x.depth+1);
            gathers+=gate::action[p]==5;
            low+=gate::ready[p]<60;
            late+=x.born>2400;
        }
        panel.lives.push_back(infant);
        if (!panel.first_birth) panel.first_birth=step;
        panel.last_birth=step;
        if (low) {
            assert(threshold==54 && step<=512);
            if (!panel.first_below60) panel.first_below60=step;
            ++panel.below60_births;
        }
        if (step<=2400) {
            panel.generation=std::max(panel.generation,long(infant.depth));
            panel.last_early=step;
            panel.one+=a>256 || b>256;
            panel.two+=a>256 && b>256;
            if (a>256 && b>256 && !panel.first_both) panel.first_both=step;
            panel.after_founders+=step>512;
            panel.via_gather+=gathers;
            panel.early_all_gather+=gathers==2;
            panel.early_all_rest+=!gathers;
            ++panel.early_births;
        } else {
            assert(!gathers);
            if (!panel.first_closed) panel.first_closed=step;
            panel.late_parent+=late>0;
            ++panel.late_births;
        }
    }

    void after(Arena& z,std::uint64_t tick) {
        Spare::after(z,tick);
        for (int j=0;j<kCapacity;++j) if (panel.ids[j]) {
            auto& x=panel.lives[panel.ids[j]];
            const int act=gate::action[j];
            x.gathered|=act==5;
            x.gained|=gate::amount[j]>0;
            x.lost_food|=gate::amount[j]<0;
            x.only_rest&=act==0;
            x.attempted|=act>=1 && act<=4;
            assert(bool(x.cause)==(!z.w.alive(j) || panel.ids[j]!=z.w.ids()[j]));
        }
        if (tick>=2400) return;
        if (panel.last_birth==long(tick+1)) {
            assert(panel.population_stage==5);
            std::fill_n(panel.tail,6,0);
        } else ++panel.tail[panel.population_stage];
    }
};

void cohort(int which,int seed_index) {
    long n=0,alive=0,stage[7]{},causes[4]{},overlap=0,links=0;
    long gather=0,gain=0,negative=0,attempt=0,moved=0,rest=0;
    long low_gather=0,low_gain=0,low_peak=0,low_rest=0,low_move=0,low_energy=0;
    for (std::size_t id=1;id<panel.lives.size();++id) {
        auto& x=panel.lives[id];
        if (which==0 ? x.born!=0 : which==1 ? !x.born || x.born>512 : !x.born) continue;
        ++n;
        ++stage[x.stage];
        ++causes[x.cause];
        overlap+=x.overlap;
        links+=x.children;
        gather+=x.gathered;
        gain+=x.gained;
        negative+=x.lost_food;
        attempt+=x.attempted;
        moved+=x.moved;
        rest+=x.only_rest;
        assert(!x.moved || x.attempted);
        if (!x.stage) {
            low_gather+=x.gathered;
            low_gain+=x.gained;
            low_peak+=x.peak>=54;
            low_rest+=x.only_rest;
            low_move+=x.attempted;
            low_energy+=x.cause==1;
        }
        alive+=!x.cause;
    }
    assert(which==2 || !alive);
    assert(which!=0 || n==256);
    std::cout<<"cohort,"<<seed_index<<','<<which<<','<<n;
    for (auto x:stage) std::cout<<','<<x;
    for (auto x:causes) std::cout<<','<<x;
    for (auto x:{overlap,links,gather,gain,negative,attempt,moved,rest,low_gather,low_gain,
                 low_peak,low_rest,low_move,low_energy}) std::cout<<','<<x;
    std::cout<<'\n';
}

void population(const Arena& z,int step,int seed_index) {
    long negative=0,rich=0,bred=0,gather=0,wide=0,both=0,living=0;
    const auto* t=field<std::int16_t>(z.w.row,kExpressedTraitOffset);
    const auto* balance=field<std::int16_t>(z.w.row,kEnergyOffset);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& x=panel.lives[field<std::uint64_t>(z.w.row,kAgentIdOffset)[j]];
        ++living;
        negative+=t[expressed_trait_index(0,j)]<0;
        rich+=balance[j]>=60;
        bred+=x.children>0;
        gather+=x.gathered;
        wide+=z.net[j].size()>0;
        both+=x.depth>=2;
        assert(!x.cause);
    }
    std::cout<<"population,"<<seed_index<<','<<step;
    for (long x:{living,negative,rich,bred,gather,wide,both}) std::cout<<','<<x;
    std::cout<<'\n';
}
}

int main(int argc,char** argv) {
    using namespace establish;
    unsigned seed;
    int arm;
    if (argc!=2 || !(std::cin>>seed>>arm) || arm<0 || arm>1) return 2;
    const std::string base=argv[1];
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    snapshot(*z,base+".start");
    Habitat env(seed,interleaved,2,limit,60);
    Early w(base);
    w.pool=true;
    w.mode=1;
    Test test;
    test.inspect=true;
    long ticks=0,decisions=0,paid=0,growths=0,points=0,births=0,all_probes=0,all_changes=0;
    for (int step:{512,2400,4800}) {
        env.minimum=threshold=step==512 && arm ? 54 : 60;
        w.q={};
        auto c=play(*z,env,step==512 ? 512 : step==2400 ? 1888 : 2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        ticks+=c.ticks; decisions+=c.decisions; paid+=w.q.paid;
        growths+=c.changes.additions; points+=c.changes.point_changes;
        births+=c.births; all_probes+=c.probes; all_changes+=c.different;
        assert(long(z->w.header()[kBirthCount])==births);
        assert(long(z->w.header()[kDeathCount])==panel.death_count);
        assert(panel.mating_checks==ticks && gate::stats.checked==decisions);
        assert(c.active==256+births-panel.death_count);
        population(*z,step,arm);
        if (step!=4800) {
            std::cout<<"window,"<<arm<<','<<step;
            for (long x:{ticks,decisions,births,paid,w.placed,panel.death_count}) std::cout<<','<<x;
            std::cout<<'\n';
        }
        if (step==2400) {
            assert(w.grand==panel.one && w.two==panel.two);
            assert(gate::stats.gather_parents==panel.via_gather);
            for (int i=0;i<3;++i) cohort(i,arm);
            snapshot(*z,base+".gate");
        }
    }
    snapshot(*z,base+".end");
    auto& p=panel;
    assert(p.early_births+p.late_births==births && p.lives.size()==257+unsigned(births));
    std::cout<<"total,"<<arm;
    for (long x:{ticks,decisions,births,paid,growths,w.eligible,w.populated,w.placed,w.inherited,w.lost,
                 w.twin_checks,w.first_mark,w.first_inherited,w.first_open,points,all_probes,all_changes,
                 p.first_birth,p.last_early,p.one,p.two,p.first_both,p.after_founders,p.via_gather,
                 p.early_all_gather,p.early_all_rest,p.generation,p.late_births,p.late_parent,p.first_closed,
                 p.eligible54,p.eligible54_ticks,p.first54,p.below60_births,p.first_below60})
        std::cout<<','<<x;
    for (auto x:p.tail) std::cout<<','<<x;
    std::cout<<'\n';
    return std::cout.flush() ? 0 : 1;
}
