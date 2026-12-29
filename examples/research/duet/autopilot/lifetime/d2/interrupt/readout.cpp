// Only the disposable CPU copy includes this readout.
namespace interrupt {
enum Arm { full, additive, one_step, reset, sham, scrambled };
struct Table {
    int actions, updates;

    void express(std::int32_t* policy,int j,int state) const {
        const int row=actions>>(3*state);
        const int low=2*(row&1)-1, mid=2*((row>>1)&1)-1, high=2*((row>>2)&1)-1;
        assert(low!=high || low==mid);
        for (int action:{0,5}) {
            const int sign=action==5 ? 1 : -1;
            policy[expressed_policy_index(action,0,j)]=std::uint8_t(sign*mid);
            policy[expressed_policy_index(action,2,j)]=std::uint8_t(sign*2*(high-low));
        }
    }

    int next(int state,int scent,bool gain) const {
        return (updates>>(2*(3*state+1+scent)+gain))&1;
    }
};

void run(const Arena& source,const RosterSample& parent,int j,const Table& table,
         int initial,Arm arm,const int* cue,const int* other,int gap) {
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
    for (int phase=0;phase<3;++phase) for (int t=0;t<16+gap && z->live();++t) {
        table.express(policy,j,state);
        const int target=phase==1 ? -initial : initial;
        const bool pause=8<=t && t<8+gap;
        const int k=pause ? 0 : 16*phase+(t<8 ? t : t-gap);
        const int scent=pause ? 0 : cue[k];
        const bool good=!pause && (arm==scrambled ? other[k] : cue[k])==target;
        decision(*z,*w,env,j,scent,good);
        const int sensed=live_score.features[8]/16;
        const int bit=(table.actions>>(3*state+1+sensed))&1;
        assert(scent==sensed && gate::action[j]==5*bit && live_score.scores[5*bit]>0);
        assert(live_score.scores[5*bit]==-live_score.scores[5*(1-bit)]);
        const int previous=state;
        int feedback=-1,updated=-1;
        const bool intervene=(arm==reset || arm==sham) && t==7+gap && z->live();
        if (z->live()) {
            feedback=gate::ready[j]>gate::before[j];
            state=updated=table.next(state,sensed,feedback);
            if (intervene) {
                const int saved=state;
                state=arm==reset ? 0 : saved;
            }
        }
        std::cout<<"bit "<<previous<<' '<<feedback<<' '<<updated<<' '
                 <<intervene<<' '<<state<<'\n';
    }
}
}

void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    interrupt::Table tables[3]{};
    if (!(std::cin>>uid)) std::abort();
    for (auto& table:tables) {
        if (!(std::cin>>table.actions>>table.updates)) std::abort();
        assert(0<=table.actions && table.actions<64 && 0<=table.updates && table.updates<4096);
    }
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
    for (int gap:{4,12}) {
        int duration, cue[48], other[48];
        if (!(std::cin>>duration) || duration!=gap) std::abort();
        for (int t=0;t<48;++t) {
            if (!(std::cin>>cue[t]>>other[t])) std::abort();
            assert(abs(cue[t])==1 && abs(other[t])==1);
        }
        std::cout<<"gap "<<gap<<'\n';
        for (int initial:{-1,1}) for (int code=interrupt::full;code<=interrupt::scrambled;++code)
            interrupt::run(z,parent,j,tables[code<3 ? code : 0],initial,interrupt::Arm(code),cue,other,gap);
    }
}
