// Included in the disposable stock-32 ecology translation unit. Its decision()
// performs the real native action, debit, harvest, death and survivor update.
namespace threshold {
constexpr const char* arms[] = {
    "switch", "steady", "scrambled", "sham", "reset1", "reset2", "fixed", "adaptive"
};
enum Arm { switched, stable, noise, sham_copy, first_reset, second_reset, fixed, adaptive };

struct Plan {
    int start[3]{}, n{};
    int cue[88]{}, random_good[88]{};
    int phase(int t) const { return (t>=start[1]) + (t>=start[2]); }
    static int regime(int initial,int phase) { return phase==1 ? -initial : initial; }
    static bool harvest(int cue,bool middle) { return cue>0 || (!cue && middle); }
};

struct Copy {
    Arena z;
    Loop meter;
    unsigned seed;
    int waiting{};
    Copy(const Arena& source,const RosterSample& watch):z(source),meter(watch),seed(watch.seed) {
        meter.pool=false;
        meter.frozen=true;
        meter.q={};
    }

    // Supplied calibration policies only. Like the reference relay they
    // change the expressed motor terms, leaving physical action selection,
    // the charge, private updates and the inherited alleles in place.
    void supplied(int j) {
        auto* policy=field<std::int32_t>(z.w.row,kExpressedPolicyOffset);
        for (auto& unit:z.net[j].units) unit.out.fill(0);
        static_assert(kFeatures==16 && kActions==7);
        for (int a=0;a<kActions;++a) {
            for (int f=0;f<4;++f) policy[expressed_policy_index(a,f,j)]=0;
            const int bias=a==0 ? 0 : (a==5 && !waiting ? 1 : -1);
            policy[expressed_policy_index(a,0,j)]=std::uint8_t(bias);
        }
        policy[expressed_policy_index(5,2,j)]=4; // feature 8, low byte
    }

    void step(int j,Arm arm,int cue,bool good) {
        if (arm>=fixed) supplied(j);
        Offer env(seed);
        decision(z,meter,env,j,cue,good);
        // Only a completed surviving middle offer advances this supplied
        // timer. No hidden target, future payoff, phase or switch is read.
        if (arm==adaptive && z.live() && !live_score.features[8]) {
            if (waiting) --waiting;
            else if (gate::action[j]==5 && gate::ready[j]<gate::before[j]) waiting=3;
        }
    }
};

void section(int initial,Arm arm,int phase,const char* label) {
    std::cout<<"path "<<initial<<' '<<arms[arm]<<' '<<phase<<' '<<label<<'\n';
}

void assay(const Arena& source,const RosterSample& parent,const Plan& plan,int initial,Arm arm) {
    const int j=parent.chosen;
    auto active=std::make_unique<Copy>(source,parent);
    std::unique_ptr<Copy> cuts[3];
    section(initial,arm,-1,"trace");
    for (int t=0;t<plan.n && active->z.live();++t) {
        const int phase=plan.phase(t);
        if (phase && t==plan.start[phase] &&
            (arm==sham_copy || (phase==1 && arm==first_reset) || (phase==2 && arm==second_reset))) {
            auto fork=std::make_unique<Copy>(*active);
            auto& h=fork->z.net[j].h;
            if (arm!=sham_copy) std::fill(h.begin(),h.end(),0);
            active=std::move(fork);
        }
        const bool middle=arm==noise ? bool(plan.random_good[t]) :
                          Plan::regime(initial,arm==stable ? 0 : phase)>0;
        active->step(j,arm,plan.cue[t],Plan::harvest(plan.cue[t],middle));
        if (t==plan.start[phase]+15 && active->z.live())
            cuts[phase]=std::make_unique<Copy>(*active);
    }
    // Frozen common target even when the factual schedule would now switch.
    // Every anchor and each four-tick continuation gets a separate copy.
    for (int phase=0;phase<3;++phase) {
        const bool middle=Plan::regime(initial,phase)>0;
        for (int cue:{-1,1}) {
            section(initial,arm,phase,cue<0 ? "low" : "high");
            if (cuts[phase]) {
                auto fork=std::make_unique<Copy>(*cuts[phase]);
                fork->step(j,arm,cue,cue>0);
            }
        }
        section(initial,arm,phase,"future");
        if (cuts[phase]) {
            auto fork=std::make_unique<Copy>(*cuts[phase]);
            for (int cue:{0,-1,1,0}) {
                if (!fork->z.live()) break;
                fork->step(j,arm,cue,Plan::harvest(cue,middle));
            }
        }
    }
}

// Compare the native state and private history of two one-tick parent
// continuations bracketing the entire assay. A second pair sees only the
// isolation procedure. Neither receives the food or scent intervention.
void continuation(const Arena& source,const RosterSample& parent,const std::string& path,bool alone) {
    auto z=std::make_unique<Arena>(source);
    auto meter=std::make_unique<Loop>(parent);
    meter->q={};
    if (alone) {
        isolate(*z,parent.chosen);
        meter->pool=false;
        meter->frozen=true;
    }
    const Habitat env(parent.seed,interleaved,2,limit,60);
    const int initial=z->live();
    const auto c=play(*z,env,1,144,!alone,Test{},*meter);
    assert(c.ticks==1 && z->w.header()[kNextAbsoluteTick]==entry_tick+1);
    assert(c.decisions==initial && (!alone || initial==1));
    keep_state(*z,path);
    std::cout<<"control "<<alone<<' '<<c.decisions<<' '<<c.active<<' '<<c.births
             <<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<meter->q.paid<<'\n';
}
}

void living_probe(Arena& source,const RosterSample& parent,const std::string& path) {
    using namespace threshold;
    std::uint64_t uid;
    int first,second;
    if (!(std::cin>>uid>>first>>second)) std::abort();
    assert(first!=second && first>=16 && second>=16 && first+second+16<=88);
    Plan plan;
    plan.start[1]=first;
    plan.start[2]=first+second;
    plan.n=first+second+16;
    for (int t=0;t<plan.n;++t)
        if (!(std::cin>>plan.cue[t]>>plan.random_good[t])) std::abort();
    const int j=parent.chosen;
    assert(j>=0 && source.w.header()[kNextAbsoluteTick]==entry_tick);
    if (!source.w.alive(j) || source.w.ids()[j]!=uid) {
        for (int k=0;k<kCapacity;++k) assert(!source.w.alive(k) || source.w.ids()[k]!=uid);
        std::cout<<"lost "<<uid<<'\n';
        return;
    }
    entry(source,j);
    continuation(source,parent,path+".parent",false);
    continuation(source,parent,path+".isolated",true);
    auto subject=std::make_unique<Arena>(source);
    isolate(*subject,j);
    calibrate(*subject,parent,j);
    for (int sign:{1,-1})
        for (int arm=threshold::switched;arm<=threshold::adaptive;++arm)
            assay(*subject,parent,plan,sign,threshold::Arm(arm));
    continuation(source,parent,path+".parent_after",false);
    continuation(source,parent,path+".isolated_after",true);
    keep_state(source,path+".after");
}
