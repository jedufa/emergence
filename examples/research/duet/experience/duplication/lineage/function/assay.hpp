// Private CPU challenge observer. Included inside the archived driver's namespace.
namespace functional {
constexpr int locus=link(2,0);
static_assert(locus==31 && kActions==7);
enum Arm {
    intact, erase_links, erase_target, rescue_target, erase_direct, erase_downstream,
    formula, silence, positive, negative, reverse_value, previous, current, span,
    direct_zero, direct_previous, direct_current, direct_reverse, matched_rotate,
    arm_count
};
constexpr int first_direct=direct_zero;
constexpr int direct_count=arm_count-first_direct;
constexpr int risk=384, horizon=14400;
constexpr unsigned long long fork_tick=57600;
using Polynomial=std::array<int,3>;
int sat(int x) { return clamp_int(x,-limit,limit); }
Polynomial polynomial(const Pair& g) {
    const auto sense=[&](int i){return sgn(g.get(input(i)));};
    const int e20=g.edge(2,0,false),e21=g.edge(2,1,false),e10=g.edge(1,0,false);
    return {sense(2),e20*sense(0)+e21*sense(1),e21*e10*sense(0)};
}

struct Impact {
    long samples{},different{},factual_gather{},factual_rest{},other{};
    long wins{},losses{},credit{},regret{},good_gather{},bad_gather{},good_rest{},bad_rest{};
    void add(int actual,int compare,int intake,bool bad) {
        ++samples;
        if (actual==compare) return;
        ++different;
        if (actual==5 && compare==0) {
            ++factual_gather;
            if (bad) ++bad_gather; else ++good_gather;
        } else if (actual==0 && compare==5) {
            ++factual_rest;
            if (bad) ++bad_rest; else ++good_rest;
        } else { ++other; return; }
        const int net=(actual==5 ? 1 : -1)*(intake-1);
        wins+=net>0;
        losses+=net<0;
        credit+=std::max(0,net);
        regret+=std::max(0,-net);
    }
    void print() const {
        for (long x:{samples,different,factual_gather,factual_rest,other,wins,losses,
                     credit,regret,good_gather,bad_gather,good_rest,bad_rest}) std::cout<<','<<x;
    }
};

struct Probe : Spare {
    explicit Probe(const Spare& parent,const Habitat& field,int a)
        :Spare(parent),env(field),arm(a) { pool=false; frozen=true; q={}; }
    const Habitat& env;
    const int arm;
    bool carrier[kCapacity]{},target[kCapacity]{},effective[kCapacity]{};
    unsigned group[kCapacity]{};
    int rotated[kCapacity]{};
    Circuit private_net[kCapacity];
    long eligible{},mature{},carrier_decisions{},changed_scores{},target_births{},clipped{};
    long sampled{},probed{},nontrivial_rotations{};
    int executed[kCapacity]{},predicted[kCapacity]{};
    Impact impact[direct_count]{};

    // Full detail for row 2. At this target, both inputs from the two
    // preceding units add B and the second one also contributes -C.
    static int reconstructed(int a,int b,int c) {
        return sat(-a+sat(b)+sat(b-sat(c)));
    }
    int replacement(int a,int b,int c) const {
        switch (arm) {
            case formula: return reconstructed(a,b,c);
            case silence: return 0;
            case positive: return 1;
            case negative: return -1;
            case reverse_value: return -reconstructed(a,b,c);
            case previous: return sat(b-c);
            case current: return sat(b-a);
            case span: return sat(a-c);
            default: std::abort();
        }
    }

    // One uninterrupted shadow update. The native hidden state stays intact.
    void advance_shadow(const Arena& z,int j,int lag) {
        auto& net=private_net[j];
        const auto& r=z.record[j];
        net.step(r.back(lag),limit);
        if (arm>=formula && arm<=span && r.age>=lag+2) {
            assert(target[j]);
            net.h[2]=replacement(r.back(lag),r.back(lag+1),r.back(lag+2));
        }
    }

    void classify(const Arena& z,int j) {
        const auto& g=z.genes[j];
        const auto& d=family[j];
        carrier[j]=d.side[0][locus] || d.side[1][locus];
        target[j]=effective[j]=false;
        if (!carrier[j]) return;
        Pair cut=g;
        for (int a:{0,1}) if (d.side[a][locus]) {
            assert(g.copy[a].read(locus)==-1);
            cut.copy[a].bases[locus]=0;
        }
        target[j]=polynomial(g)==Polynomial{-1,2,-1} &&
                  polynomial(cut)==Polynomial{-1,1,-1};
        if (target[j]) {
            unsigned key=0;
            for (int weight:z.net[j].units[2].out) {
                assert(weight>=-6 && weight<=6);
                key=key*13u+unsigned(weight+6);
            }
            group[j]=key;
        }
        const bool remove=arm==erase_links || (arm==rescue_target && !target[j]) ||
            (target[j] && (arm==erase_target || arm==erase_direct || arm==erase_downstream));
        const bool transform=target[j] && arm>=formula && arm<=span;
        if (!(remove || transform)) return;
        effective[j]=true;
        auto& net=private_net[j];
        net.express(remove ? cut : g,false);
        const auto& r=z.record[j];
        // Six actual observations suffice for all paths; use chronological
        // earlier readings for any replacement in the initial replay.
        for (int k=std::min(r.age,net.size());k>=1;--k) advance_shadow(z,j,k);
        if (remove) {
            int check[128];
            r.replay(net,limit,check,128);
            assert(std::equal(net.h.begin(),net.h.end(),check));
        }
        if (arm==formula) assert(net.h==z.net[j].h);
    }
    void initialize(const Arena& z) {
        int n=0,t=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            classify(z,j);
            n+=carrier[j];
            t+=target[j];
        }
        assert(n==207 && t==137);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        classify(z,j);
        target_births+=target[j];
    }
    void rotate(const Arena& z) {
        int slots[kCapacity],count=0;
        for (int j=0;j<kCapacity;++j)
            if (z.w.alive(j) && target[j] && z.record[j].age>=3) slots[count++]=j;
        std::sort(slots,slots+count,[&](int a,int b){
            return group[a]==group[b] ? a<b : group[a]<group[b];
        });
        for (int begin=0;begin<count;) {
            int end=begin+1;
            while (end<count && group[slots[end]]==group[slots[begin]]) ++end;
            int votes[3]{};
            for (int k=begin;k<end;++k) {
                const int j=slots[k],from=slots[k+1==end ? begin : k+1];
                assert(z.net[j].units[2].out==z.net[from].units[2].out);
                rotated[j]=sgn(z.net[from].h[2]);
                const int raw=sgn(z.net[j].h[2]);
                ++votes[raw+1];
                --votes[rotated[j]+1];
                nontrivial_rotations+=raw!=rotated[j];
            }
            assert(!votes[0] && !votes[1] && !votes[2]);
            begin=end;
        }
    }
    int direct_sign(const Arena& z,int j,int kind) const {
        const auto& r=z.record[j];
        assert(target[j] && r.age>=3);
        switch (kind) {
            case direct_zero: return 0;
            case direct_previous: return sgn(r.back(2)-r.back(3));
            case direct_current: return sgn(r.back(2)-r.back(1));
            case direct_reverse: return -sgn(z.net[j].h[2]);
            case matched_rotate: return rotated[j];
            default: std::abort();
        }
    }
    static void change_sign(const Arena& z,int j,int from,int to,int* scores) {
        const auto& out=z.net[j].units[2].out;
        for (int k=0;k<kActions;++k) scores[k]+=(to-from)*z.env.gain*out[k];
    }
    void rescore(const Arena& z,int j,int* score) {
        int alt[kActions];
        std::copy_n(score,kActions,alt);
        const auto& original=z.net[j];
        if (effective[j]) {
            const auto& net=private_net[j];
            if (arm==formula) assert(original.h==net.h);
            if (arm==erase_direct) {
                change_sign(z,j,sgn(original.h[2]),sgn(net.h[2]),alt);
            } else {
                net.scores(net.h.data(),z.env.gain,alt);
                if (arm==erase_downstream)
                    change_sign(z,j,sgn(net.h[2]),sgn(original.h[2]),alt);
            }
        } else if (arm>=first_direct && target[j] && z.record[j].age>=3) {
            change_sign(z,j,sgn(original.h[2]),direct_sign(z,j,arm),alt);
        }
        if (!std::equal(alt,alt+kActions,score)) {
            ++changed_scores;
            std::copy_n(alt,kActions,score);
        }
    }

    // All counterfactual alternatives here share a factual trajectory.
    void audit(Arena& z,uint2 key,const int* scores) {
        ++sampled;
        alignas(64) std::uint8_t sites[kStateBytes];
        std::memcpy(sites,z.w.row,kStateBytes);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
        std::fill_n(executed,kCapacity,-1);
        const auto* traits=field<std::int16_t>(sites,kExpressedTraitOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && target[j] && z.record[j].age>=3) {
            ++probed;
            const auto* score=scores+j*kActions;
            auto choose=[&](const int* s){return controller_action(sites,j,memory::mask,key,0,s);};
            executed[j]=choose(score);
            const int site=z.w.positions()[j];
            const int resource=field<std::uint16_t>(sites,kResourceOffset)[site];
            const int amount=std::min(resource,4+(abs(int(traits[expressed_trait_index(2,j)]))&3));
            const bool bad=env.spoiled(site,tick,risk);
            const int potential=bad ? -amount : amount;
            predicted[j]=executed[j]==5 ? potential : 0;
            for (int k=first_direct;k<arm_count;++k) {
                int alt[kActions];
                std::copy_n(score,kActions,alt);
                change_sign(z,j,sgn(z.net[j].h[2]),direct_sign(z,j,k),alt);
                impact[k-first_direct].add(executed[j],choose(alt),potential,bad);
            }
        }
    }
    void charge(Arena& z,uint2 key,int* scores) {
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const bool observe=arm==intact && (tick-fork_tick)%19==0;
        if (observe || arm==matched_rotate) rotate(z);
        if (observe) audit(z,key,scores);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && carrier[j]) {
            ++carrier_decisions;
            if (target[j]) {
                ++eligible;
                const auto& r=z.record[j];
                if (r.age>=3) {
                    ++mature;
                    const int a=r.back(1),b=r.back(2),c=r.back(3);
                    assert(reconstructed(a,b,c)==z.net[j].h[2]);
                    clipped+=z.net[j].h[2]!=-a+2*b-c;
                }
            }
            rescore(z,j,scores+j*kActions);
        }
        Watch::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        if (arm==intact && (tick-fork_tick)%19==0)
            for (int j=0;j<kCapacity;++j) if (executed[j]>=0) {
                assert(gate::action[j]==executed[j] && gate::amount[j]==predicted[j]);
            }
        for (int j=0;j<kCapacity;++j)
            if (z.w.alive(j) && effective[j] && z.record[j].age) advance_shadow(z,j,1);
    }
};

void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int arm) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Probe>(parent,env,arm);
    w->initialize(*z);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,horizon,risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    int final_targets=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) final_targets+=w->target[j];
    std::cout<<"result,"<<env.seed<<','<<arm;
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                 w->carrier_decisions,w->eligible,w->mature,w->changed_scores,w->target_births,
                 long(final_targets),w->clipped,w->nontrivial_rotations})
        std::cout<<','<<x;
    std::cout<<'\n';
    if (arm==intact) {
        for (int k=0;k<direct_count;++k) {
            assert(w->impact[k].samples==w->probed);
            std::cout<<"audit,"<<env.seed<<','<<(k+first_direct)<<','<<w->sampled;
            w->impact[k].print();
            std::cout<<'\n';
        }
    }
    std::cout.flush();
    const auto path=base+"."+std::to_string(env.seed)+"."+std::to_string(arm);
    // Retain the actual genome and ordinary hidden state in the historical
    // boundary format. Hash the auxiliary state independently.
    snapshot(*z,path);
    auto* out=std::fopen((path+".shadow").c_str(),"wbx");
    assert(out);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& net=w->effective[j] ? w->private_net[j] : z->net[j];
        if (arm==formula) assert(net.h==z->net[j].h);
        put(out,&j);
        const int size=net.size();
        put(out,&size);
        put(out,net.h.data(),net.h.size());
    }
    if (std::fclose(out)) std::abort();
}
} // namespace functional
