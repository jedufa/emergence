// Loaded in disposable W32 copies after the unmodified historical development.
namespace colony {
enum Arm { full, two, clear, sham, scrambled, one, last };
struct Item {int cue, other, flip, end;};
void play_copy(const Arena& src, const RosterSample& sample, int j, int genome,
               int initial, Arm arm, const Item* items, int size) {
    auto z=std::make_unique<Arena>(src);
    auto meter=observer(sample);
    Offer env(sample.seed);
    for (auto& u:z->net[j].units) u.out.fill(0);
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    interrupt::Table table{genome&63,genome>>6};
    if (arm==one) table={12,1170};
    if (arm==last) table={12,0};
    int state=0, previous=0;
    bool rose=false;
    for (int t=0;t<size && z->live();++t) {
        const auto x=items[t];
        table.express(policy,j,state);
        const int paying=x.flip ? -initial:initial;
        decision(*z,*meter,env,j,x.cue,x.cue==paying);
        if (!z->live()) break;
        const int sensed=live_score.features[8]/16;
        assert(sensed==x.cue);
        const bool eat=gate::action[j]==5;
        bool gain=gate::ready[j]>gate::before[j];
        if (arm==scrambled && sensed && eat) gain=x.other==paying;
        if (arm==last) {
            if (sensed && eat && !gain) state=1-state;
        } else {
            if (arm==two) state=t==0 ? 0 : table.next(0,previous,rose);
            state=table.next(state,sensed,gain);
            if ((arm==clear || arm==sham) && x.end) {
                int saved=state;
                state=0;
                if (arm==sham) state=saved;
            }
        }
        previous=sensed;
        rose=gain;
    }
}
}
void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    int count;
    if (!(std::cin>>uid>>count)) std::abort();
    int j=parent.chosen;
    assert(j>=0 && z.w.header()[kNextAbsoluteTick]==entry_tick && count==32);
    assert(z.w.alive(j) && z.w.ids()[j]==uid);
    entry(z,j);
    isolate(z,j);
    calibrate(z,parent,j);
    for (int i=0;i<count;++i) {
        int id,g;
        if (!(std::cin>>id>>g)) std::abort();
        assert(id>=0 && id<128 && g>=0 && g<262144);
        for (int f=0;f<2;++f) {
            int n;
            if (!(std::cin>>n)) std::abort();
            assert(n==(f ? 84:66));
            colony::Item tape[84]{};
            for (int k=0;k<n;++k) {
                auto& x=tape[k];
                if (!(std::cin>>x.cue>>x.other>>x.flip>>x.end)) std::abort();
                assert(abs(x.cue)<=1 && abs(x.other)<=1);
            }
            for (int sign:{-1,1}) for (int arm=0;arm<=colony::last;++arm) {
                std::cout<<"trial "<<id<<' '<<f<<' '<<sign<<' '<<arm<<'\n';
                colony::play_copy(z,parent,j,g,sign,colony::Arm(arm),tape,n);
            }
        }
    }
}
