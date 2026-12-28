// Included only in the temporary CPU copy, in place of living_probe.
// This readout is supplied by the experimenter. No inherited genome,
// world transition, subsidy or native action selection is edited.
namespace relay {
enum Rule { energy, bin, harvest, fixed, ungated, shuffle };

bool change(Rule rule,int action,int before,int after,int amount) {
    auto band=[](int x){return std::clamp(x/8-16,-127,127);};
    switch (rule) {
        case energy:
        case shuffle: return action==5 && after<before;
        case bin:     return action==5 && band(after)<band(before);
        case harvest: return amount<0;
        case fixed:   return false;
        case ungated: return after<before;
    }
    std::abort();
}

void run(Arena& z,const RosterSample& parent,int j,int initial,Rule rule,
         const int* cue,const int* other,int first,int second) {
    auto fork=std::make_unique<Arena>(z);
    auto w=observer(parent);
    Offer env(parent.seed);
    auto* policy=field<std::int32_t>(fork->w.row,kExpressedPolicyOffset);
    for (auto& u:fork->net[j].units) u.out.fill(0);
    static_assert(kFeatures==16 && kActions==7);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    int direction=1;
    std::cout<<"branch "<<initial<<' '<<int(rule)<<'\n';
    for (int t=0;t<first+second+16 && fork->live();++t) {
        // Feature 8 is the low signed byte of the third weight pack.
        policy[expressed_policy_index(5,2,j)]=std::uint8_t(direction);
        const int target=t>=first && t<first+second ? -initial : initial;
        const bool good=(rule==shuffle ? other[t] : cue[t])==target;
        decision(*fork,*w,env,j,cue[t],good);
        assert(gate::action[j]==(direction*cue[t]>0 ? 5 : 0));
        if (fork->live() && change(rule,gate::action[j],gate::before[j],gate::ready[j],
                                  gate::amount[j])) direction=-direction;
    }
}
}

void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    int first,second,polarity;
    if (!(std::cin>>uid>>first>>second>>polarity)) std::abort();
    const int j=parent.chosen;
    assert(j>=0 && first>=16 && second>=16 && first+second+16<=256);
    int cue[256],other[256];
    for (int t=0;t<first+second+16;++t) if (!(std::cin>>cue[t]>>other[t])) std::abort();
    if (!z.w.alive(j) || z.w.ids()[j]!=uid) {
        for (int k=0;k<kCapacity;++k) assert(!z.w.alive(k) || z.w.ids()[k]!=uid);
        std::cout<<"lost "<<uid<<'\n';
        return;
    }
    assert(z.w.header()[kNextAbsoluteTick]==entry_tick);
    entry(z,j);
    isolate(z,j);
    calibrate(z,parent,j);
    for (int initial:{polarity,-polarity})
        for (int code=relay::energy;code<=relay::shuffle;++code)
            relay::run(z,parent,j,initial,relay::Rule(code),cue,other,first,second);
}
