// Follow-up to the Stage 1 earlier-change substitution. Uses its exact
// genotype classifier and the same marker inheritance in the archived driver.
namespace direction {
enum Operation {
    intact, ternary, positive_binary, negative_binary, positive_only, negative_only,
    direct_ternary, direct_positive_binary, direct_negative_binary,
    lag1, lag2, lag3, lag4, lag5, operation_count
};
struct Value {
    long switches{},factual{},opposite{},expected_times_four{};
    void add(int actual,int compare,int amount,bool bad,bool alternate_bad) {
        if (!((actual==5 && compare==0) || (actual==0 && compare==5))) return;
        ++switches;
        int direction=actual==5 ? 1 : -1;
        factual+=direction*((bad ? -amount : amount)-1);
        opposite+=direction*((alternate_bad ? -amount : amount)-1);
        // E[signed amount - 1] = amount * (1 - 2*384/1024) - 1.
        expected_times_four+=direction*(amount-4);
    }
    void print() const {
        for (long x:{switches,factual,opposite,expected_times_four}) std::cout<<','<<x;
    }
};
struct Direction : functional::Probe {
    explicit Direction(const Spare& parent,const Habitat& field,int a)
        :functional::Probe(parent,field,functional::intact),op(a) {}
    const int op;
    long samples{},same_site{},simple{},positive_alone{},negative_alone{},both{},neither{};
    long eligible_changes{},changed_signs{},source_ties{};
    Value matched{},older{};

    bool propagate() const { return op>=ternary && op<=negative_only; }
    int code(int d) const {
        switch (op) {
            case ternary: case direct_ternary: return sgn(d);
            case positive_binary: case direct_positive_binary: return d>0 ? 1 : -1;
            case negative_binary: case direct_negative_binary: return d<0 ? -1 : 1;
            case positive_only: return d>0 ? 1 : 0;
            case negative_only: return d<0 ? -1 : 0;
            default: std::abort();
        }
    }
    void step(const Arena& z,int j,int lag) {
        auto& net=private_net[j];
        const auto& r=z.record[j];
        net.step(r.back(lag),limit);
        if (r.age>=lag+2) net.h[2]=code(r.back(lag+1)-r.back(lag+2));
    }
    void prepare(const Arena& z,int j) {
        classify(z,j);
        if (!propagate() || !target[j]) return;
        auto& net=private_net[j];
        net.express(z.genes[j],false);
        for (int k=std::min(z.record[j].age,net.size());k>=1;--k) step(z,j,k);
    }
    void start(const Arena& z) {
        int n=0,t=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            prepare(z,j);
            n+=carrier[j];
            t+=target[j];
        }
        assert(n==207 && t==137);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        prepare(z,j);
        target_births+=target[j];
    }
    void inspect_choice(Arena& z,uint2 key,const int* scores) {
        rotate(z);
        alignas(64) std::uint8_t sites[kStateBytes];
        std::memcpy(sites,z.w.row,kStateBytes);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
        std::fill_n(executed,kCapacity,-1);
        const auto* traits=field<std::int16_t>(sites,kExpressedTraitOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && target[j] && z.record[j].age>=3) {
            ++samples;
            const auto& r=z.record[j];
            const auto* score=scores+j*kActions;
            auto choose=[&](const int* s){return controller_action(sites,j,memory::mask,key,0,s);};
            executed[j]=choose(score);
            auto compare=[&](int sign) {
                int alt[kActions];
                std::copy_n(score,kActions,alt);
                change_sign(z,j,sgn(z.net[j].h[2]),sign,alt);
                return choose(alt);
            };
            const int site=z.w.positions()[j];
            const int resource=field<std::uint16_t>(sites,kResourceOffset)[site];
            const int amount=std::min(resource,4+(abs(int(traits[expressed_trait_index(2,j)]))&3));
            const bool bad=env.spoiled(site,tick,functional::risk);
            const bool alternate=env.spoiled(site,tick^1u,functional::risk);
            predicted[j]=executed[j]==5 ? (bad ? -amount : amount) : 0;
            matched.add(executed[j],compare(rotated[j]),amount,bad,alternate);
            older.add(executed[j],compare(sgn(r.back(2)-r.back(3))),amount,bad,alternate);
            const int index=(r.age-2)%2;
            if (r.sites[index]!=site) continue;
            ++same_site;
            const int intake=r.amounts[index],cost=1+r.fees[index];
            const int a=r.back(1),b=r.back(2),c=r.back(3);
            if (abs(intake)<=cost || c+intake-cost!=b ||
                b+cost-abs(intake)<1 || b+cost+abs(intake)>limit) continue;
            ++simple;
            const int positive=compare(sgn(reconstructed(a,b,b+cost-abs(intake))));
            const int negative=compare(sgn(reconstructed(a,b,b+cost+abs(intake))));
            assert((intake>0 ? positive : negative)==executed[j]);
            if (positive==5 && negative!=5) ++positive_alone;
            else if (positive!=5 && negative==5) ++negative_alone;
            else if (positive==5) ++both;
            else ++neither;
        }
    }
    void charge(Arena& z,uint2 key,int* scores) {
        const auto tick=z.w.header()[kNextAbsoluteTick];
        if (op==intact && (tick-functional::fork_tick)%19==0) inspect_choice(z,key,scores);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && target[j]) {
            ++eligible;
            auto& r=z.record[j];
            mature+=r.age>=3;
            if (op==intact || r.age<(op>=lag1 ? 6 : 3)) continue;
            ++eligible_changes;
            const int original=sgn(z.net[j].h[2]);
            int sign=0;
            int alt[kActions];
            auto* p=scores+j*kActions;
            if (propagate()) {
                const auto& net=private_net[j];
                sign=sgn(net.h[2]);
                assert(sign==code(r.back(2)-r.back(3)));
                net.scores(net.h.data(),z.env.gain,alt);
                source_ties+=r.back(2)==r.back(3);
            } else {
                const int lag=op>=lag1 ? 1+op-lag1 : 2;
                const int d=r.back(lag)-r.back(lag+1);
                source_ties+=d==0;
                sign=op>=lag1 ? sgn(d) : code(d);
                std::copy_n(p,kActions,alt);
                change_sign(z,j,original,sign,alt);
            }
            changed_signs+=original!=sign;
            if (!std::equal(alt,alt+kActions,p)) {
                ++changed_scores;
                std::copy_n(alt,kActions,p);
            }
        }
        Watch::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        if (op==intact && (tick-functional::fork_tick)%19==0)
            for (int j=0;j<kCapacity;++j) if (executed[j]>=0) {
                assert(gate::action[j]==executed[j] && gate::amount[j]==predicted[j]);
            }
        if (propagate())
            for (int j=0;j<kCapacity;++j)
                if (z.w.alive(j) && target[j] && z.record[j].age) step(z,j,1);
    }
};

void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Direction>(parent,env,op);
    w->start(*z);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    int end=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) end+=w->target[j];
    std::cout<<"result,"<<env.seed<<','<<op;
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                 w->eligible,w->mature,w->eligible_changes,w->changed_signs,w->changed_scores,
                 w->source_ties,long(end)}) std::cout<<','<<x;
    std::cout<<'\n';
    if (op==intact) {
        std::cout<<"probe,"<<env.seed;
        for (long x:{w->samples,w->same_site,w->simple,w->positive_alone,w->negative_alone,
                     w->both,w->neither}) std::cout<<','<<x;
        w->matched.print();
        w->older.print();
        std::cout<<'\n';
    }
    std::cout.flush();
    const auto path=base+"."+std::to_string(env.seed)+"."+std::to_string(op);
    snapshot(*z,path);
    auto* out=std::fopen((path+".shadow").c_str(),"wbx");
    assert(out);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& net=w->propagate() && w->target[j] ? w->private_net[j] : z->net[j];
        put(out,&j);
        const int size=net.size();
        put(out,&size);
        put(out,net.h.data(),net.h.size());
    }
    if (std::fclose(out)) std::abort();
}
} // namespace direction
