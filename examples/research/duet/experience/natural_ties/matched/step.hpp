// Coordinate the two scoring interventions before advancing either world.
namespace {
constexpr int directions=kActions*kActions;
using Lanes=std::array<int,directions>;

struct Mark {
    int j,transition;
    unsigned priority;
    std::uint64_t id;
};

struct Decision {
    int real,other,planned,harvest,paid;
    int actual[kActions],revised[kActions];
};

struct Effect {
    long applied{},original{},revised{},gains{},losses{},credit{},regret{};
    long good{},bad{},positive{},negative{};
    void add(int a,int b,int x) {
        ++applied;
        original+=a;
        revised+=b;
        gains+=b>a;
        losses+=b<a;
        credit+=std::max(0,b-a);
        regret+=std::max(0,a-b);
        good+=x>0;
        bad+=x<0;
        positive+=std::max(0,x);
        negative+=std::max(0,-x);
    }
    void emit() const {
        for (long x:{applied,original,revised,gains,losses,credit,regret,good,bad,positive,negative})
            std::cout<<','<<x;
    }
};

struct Episode {
    long ticks{},decisions{},births{},paid{},checked{},gathers{},good{},bad{},earned{},lost{};
    long eligible{},candidates{},paired_ticks{},common{},applied_ticks{},by_type[directions]{};
    Effect effect[directions]{},total{};
    void emit(unsigned seed,unsigned field,int arm,int part,int active,int power,int deep) const {
        auto label=[&](const char* name) {
            std::cout<<name<<','<<seed<<','<<field<<','<<arm<<','<<part;
        };
        label("window");
        std::cout<<','<<active<<','<<power<<','<<deep;
        for (long n:{ticks,decisions,births,paid,checked,gathers,good,bad,earned,lost,eligible,candidates,
                     paired_ticks,common,applied_ticks}) std::cout<<','<<n;
        total.emit();
        std::cout<<'\n';
        for (int k=0;k<directions;++k) if (by_type[k]) {
            label("type");
            std::cout<<','<<k/kActions<<','<<k%kActions<<','<<by_type[k];
            effect[k].emit();
            std::cout<<'\n';
        }
    }
};

struct Step : LongWatch {
    Decision plan[kCapacity]{};
    std::vector<Mark> marks;
    Lanes capacity{};
    Episode m{};
    explicit Step(const LongWatch& w):LongWatch(w) {
        assert(!pool && closed && mode==-1);
        audit.frozen=true;
        marks.reserve(kCapacity);
    }

    // Group -1 is an unchanged control. Group 0 permits A=B and 1 permits A!=B.
    void prepare(Arena& z,const Habitat& env,int group,bool typed) {
        marks.clear();
        capacity.fill(0);
        if (!z.live()) return;
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(z.w.header(),tick);
        constexpr auto mask=memory::mask & ~kMutation;
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) {
            auto& d=plan[j];
            if (!z.w.alive(j)) {
                d.real=-1;
                continue;
            }
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            net.scores(net.h.data(),z.env.gain,d.actual);
            d.real=d.planned=controller_action(row,j,mask,key,0,d.actual);
            const int site=z.w.positions()[j];
            const int resource=field<std::uint16_t>(row,kResourceOffset)[site];
            const int trait=field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)];
            d.harvest=(env.spoiled(site,tick,384) ? -1 : 1)*std::min(resource,4+(abs(trait)&3));
            if (group<0 || !Natural::ready(1,net,h) || (h.back(1)!=h.back(2))!=group) continue;
            ++m.eligible;
            if (h.back(3)==h.back(2)) continue;
            Natural::evaluate(1,net,h,z.env.gain,d.revised);
            d.other=controller_action(row,j,mask,key,0,d.revised);
            if (d.other==d.real) continue;
            const int type=kActions*d.real+d.other;
            const auto id=z.w.ids()[j];
            const unsigned priority=counter_rng32({env.seed,1u},0x71d2c2u,id,tick,0);
            marks.push_back({j,type,priority,id});
            ++capacity[typed ? type : 0];
            ++m.by_type[type];
            ++m.candidates;
        }
    }

    Lanes select(Arena& z,Lanes quota,bool typed) {
        std::sort(marks.begin(),marks.end(),[](auto& a,auto& b) {
            return a.priority!=b.priority ? a.priority<b.priority : a.id<b.id;
        });
        Lanes used{};
        bool changed=false;
        for (const auto& candidate:marks) {
            const int k=typed ? candidate.transition : 0;
            if (!quota[k]) continue;
            --quota[k];
            ++used[k];
            auto& d=plan[candidate.j];
            d.planned=d.other;
            changed=true;
        }
        assert(quota==Lanes{});
        m.applied_ticks+=changed;
        if (z.live()) assess(z);
        return used;
    }

    void assess(Arena& z) {
        // Hold peers' chosen actions fixed for each private unmodified choice.
        // Debit movers at their actual destination, or at origin on a lost bid.
        const auto* row=z.w.row;
        const auto* occupancy=field<std::uint16_t>(row,kOccupancyOffset);
        const auto* terrain=field<std::uint8_t>(row,kTerrainOffset);
        const auto* trait=field<std::int16_t>(row,kExpressedTraitOffset);
        std::uint64_t best[kSites];
        std::fill_n(best,kSites,~std::uint64_t(0));
        auto moves=[](int a) { return a>=1 && a<=4; };
        for (int j=0;j<kCapacity;++j) if (plan[j].real>=0 && moves(plan[j].planned)) {
            const int target=movement_target(z.w.positions()[j],plan[j].planned);
            if (occupancy[target]==kEmpty) best[target]=std::min(best[target],z.w.ids()[j]);
        }
        for (int j=0;j<kCapacity;++j) {
            auto& d=plan[j];
            if (d.real<0) continue;
            auto payoff=[&](int a) {
                if (!a) return 0;
                if (!moves(a)) return (a==5 ? d.harvest : 0)-1;
                int site=z.w.positions()[j];
                const int target=movement_target(site,a);
                if (occupancy[target]==kEmpty && z.w.ids()[j]<=best[target]) site=target;
                return -2-int(terrain[site])-(abs(int(trait[expressed_trait_index(1,j)]))&1);
            };
            d.paid=payoff(d.planned);
            if (d.real!=d.planned) {
                const int k=kActions*d.real+d.planned;
                const int before=payoff(d.real);
                m.effect[k].add(before,d.paid,d.harvest);
                m.total.add(before,d.paid,d.harvest);
            }
        }
    }

    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            const auto& d=plan[j];
            if (d.real<0) continue;
            int* dest=scores+j*kActions;
            assert(std::equal(dest,dest+kActions,d.actual));
            if (d.planned!=d.real) std::copy_n(d.revised,kActions,dest);
        }
        LongWatch::charge(z,key,scores);
    }

    void advance(Arena& z,const Habitat& env) {
        if (!z.live()) return;
        const auto mutations=z.w.header()[kMutationCount];
        const auto verified=audit.verified;
        q={};
        const auto c=play(z,env,1,384,false,Test{},*this);
        assert(c.ticks==1 && q.billed==q.paid && !q.empty_payers);
        assert(mutations==z.w.header()[kMutationCount] && audit.verified-verified==2*c.births);
        assert(!c.changes.additions && !c.changes.deletions && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts);
        for (int j=0;j<kCapacity;++j) {
            const auto& d=plan[j];
            if (d.real<0) continue;
            assert(gate::action[j]==d.planned);
            assert(gate::amount[j]==(d.planned==5 ? d.harvest : 0));
            assert(gate::ready[j]==gate::before[j]-gate::fee[j]+d.paid);
        }
        ++m.ticks;
        m.decisions+=c.decisions;
        m.births+=c.births;
        m.paid+=q.paid;
        m.checked+=audit.verified-verified;
        m.gathers+=c.gathers;
        m.good+=c.good;
        m.bad+=c.bad;
        m.earned+=c.earned;
        m.lost+=c.lost;
    }

    void emit(Arena& z,unsigned seed,unsigned field,int arm,int part) {
        int power=0,deep=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            power+=z.net[j].size();
            deep+=z.net[j].depth()>=3;
        }
        assert(m.checked==2*m.births && m.total.applied<=m.candidates);
        m.emit(seed,field,arm,part,z.live(),power,deep);
        m={};
    }
};

struct Trajectory {
    std::unique_ptr<Arena> world;
    std::unique_ptr<Step> watch;
    Trajectory(const Arena& src,const LongWatch& w)
        :world(std::make_unique<Arena>(src)),watch(std::make_unique<Step>(w)) {}
};

void matched(Trajectory& a,Trajectory& b,unsigned seed,const Habitat& env,bool typed) {
    for (int part=1;part<=4;++part) {
        for (int i=0;i<3600;++i) {
            const bool alive=a.world->live() && b.world->live();
            if (!a.world->live() && !b.world->live()) break;
            if (alive) assert(a.world->w.header()[kNextAbsoluteTick]==b.world->w.header()[kNextAbsoluteTick]);
            a.watch->prepare(*a.world,env,0,typed);
            b.watch->prepare(*b.world,env,1,typed);
            Lanes quota{};
            for (int k=0;k<directions;++k)
                quota[k]=std::min(a.watch->capacity[k],b.watch->capacity[k]);
            for (auto* w:{a.watch.get(),b.watch.get()}) {
                w->m.paired_ticks+=alive;
                w->m.common+=!a.watch->marks.empty() && !b.watch->marks.empty();
            }
            const auto ac=a.watch->select(*a.world,quota,typed);
            const auto bc=b.watch->select(*b.world,quota,typed);
            assert(ac==bc && ac==quota);
#ifdef COPY_RING
            b.watch->advance(*b.world,env);
            a.watch->advance(*a.world,env);
#else
            a.watch->advance(*a.world,env);
            b.watch->advance(*b.world,env);
#endif
        }
        a.watch->emit(*a.world,seed,env.seed,typed ? 3 : 1,part);
        b.watch->emit(*b.world,seed,env.seed,typed ? 4 : 2,part);
    }
}

void uncoupled(Trajectory& a,unsigned seed,const Habitat& env,int arm) {
    for (int part=1;part<=4;++part) {
        for (int i=0;i<3600 && a.world->live();++i) {
            a.watch->prepare(*a.world,env,arm==0 ? -1 : arm-5,false);
            const auto used=a.watch->select(*a.world,a.watch->capacity,false);
            assert(used==a.watch->capacity);
            a.watch->advance(*a.world,env);
        }
        a.watch->emit(*a.world,seed,env.seed,arm,part);
    }
}
}
