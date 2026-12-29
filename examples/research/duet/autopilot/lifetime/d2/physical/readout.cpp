// Included only on disposable CPU copies after ecology's calibration helpers.
namespace onebit {
enum Arm { full, additive, frozen, scrambled, nonpositive, inverted };

struct Table {
    int actions, updates;

    // Both possible cues are wired before any quality is assigned. Features
    // 0 and 8 read 32 and +/-16. Gather and rest receive opposite scores.
    void express(std::int32_t* policy,int j,int state) const {
        const int low=(actions>>(2*state))&1, high=(actions>>(2*state+1))&1;
        for (int action:{0,5}) {
            const int sign=action==5 ? 1 : -1;
            policy[expressed_policy_index(action,0,j)]=std::uint8_t(sign*(low+high-1));
            policy[expressed_policy_index(action,2,j)]=std::uint8_t(sign*2*(high-low));
        }
    }

    int next(int state,bool positive_cue,bool increased) const {
        return (updates>>(4*state+2*positive_cue+increased))&1;
    }
};

void run(const Arena& source,const RosterSample& parent,int j,const Table& table,
         int initial,Arm arm,const int* cue,const int* other,int first,int second) {
    auto z=std::make_unique<Arena>(source);
    auto w=observer(parent);
    Offer env(parent.seed);
    static_assert(kFeatures==16 && kActions==7);
    for (auto& u:z->net[j].units) u.out.fill(0);
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    int state=0;
    std::cout<<"branch "<<initial<<' '<<int(arm)<<'\n';
    for (int t=0;t<64 && z->live();++t) {
        if (arm==inverted && (t==first || t==first+second)) state^=1;
        table.express(policy,j,state);
        const int target=t>=first && t<first+second ? -initial : initial;
        const bool good=(arm==scrambled ? other[t] : cue[t])==target;
        decision(*z,*w,env,j,cue[t],good);
        const bool positive=live_score.features[8]>0;
        const int bit=(table.actions>>(2*state+positive))&1;
        assert(gate::action[j]==5*bit && live_score.scores[5*bit]==32);
        assert(live_score.scores[5*(1-bit)]==-32);
        const int previous=state;
        int feedback=-1;
        if (z->live()) {
            feedback=arm!=nonpositive && gate::ready[j]>gate::before[j];
            state=arm==frozen ? 0 : table.next(state,positive,feedback);
        }
        std::cout<<"bit "<<previous<<' '<<feedback<<' '<<state<<'\n';
    }
}
}

void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    onebit::Table full{},additive{};
    if (!(std::cin>>uid>>full.actions>>full.updates>>additive.actions>>additive.updates)) std::abort();
    for (auto table:{full,additive})
        assert(0<=table.actions && table.actions<16 && 0<=table.updates && table.updates<256);
    const int j=parent.chosen;
    assert(j>=0 && z.w.header()[kNextAbsoluteTick]==entry_tick);
    if (!z.w.alive(j) || z.w.ids()[j]!=uid) {
        for (int k=0;k<kCapacity;++k) assert(!z.w.alive(k) || z.w.ids()[k]!=uid);
        std::cout<<"lost "<<uid<<'\n';
        return;
    }
    entry(z,j);
    isolate(z,j);
    calibrate(z,parent,j);
    for (int family:{0,1}) {
        int first, second, cue[64],other[64];
        if (!(std::cin>>first>>second)) std::abort();
        assert(first>=16 && second>=16 && first+second==48);
        for (int t=0;t<64;++t) {
            if (!(std::cin>>cue[t]>>other[t])) std::abort();
            assert(abs(cue[t])==1 && abs(other[t])==1);
        }
        std::cout<<"family "<<family<<'\n';
        for (int initial:{-1,1}) for (int code=onebit::full;code<=onebit::inverted;++code) {
            const auto& table=code==onebit::additive ? additive : full;
            onebit::run(z,parent,j,table,initial,onebit::Arm(code),cue,other,first,second);
        }
    }
}
