// Use identical matched bodies and a W32 action threshold for each acquired state.
namespace witness {
using Code=std::uint64_t;
struct OfferRow {int cue,flip,end;};
enum Arm { full,two,clear,sham,hold,toggle,once };
int next(Code g,int state,int cue,bool rise) {
    return (g>>(12+4*(3*state+1+cue)+2*int(rise)))&3;
}
void branch(const Arena& src,const RosterSample& parent,int j,Code g,
            int initial,int arm,const OfferRow* tape,int length) {
    auto z=std::make_unique<Arena>(src);
    auto meter=observer(parent);
    Offer env(parent.seed);
    for (auto& u:z->net[j].units) u.out.fill(0);
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    int state=0,prior=0,prefer=-1;
    bool rose=false;
    for (int t=0;t<length && z->live();++t) {
        auto x=tape[t];
        int row=arm>=hold ? (prefer<0 ? 1:4):int((g>>(3*state))&7);
        interrupt::Table{row,0}.express(policy,j,0);
        const bool good=x.cue==(x.flip ? -initial:initial);
        decision(*z,*meter,env,j,x.cue,good);
        if (!z->live()) break;
        const int c=live_score.features[8]/16;
        assert(c==x.cue);
        const bool gain=gate::ready[j]>gate::before[j];
        if (arm>=hold) {
            if (c && gate::action[j]==5 && !gain) prefer=-prefer;
            if (!c && (arm==toggle || (arm==once && prior))) prefer=-prefer;
        } else {
            if (arm==two) state=t==0 ? 0 : next(g,0,prior,rose);
            state=next(g,state,c,gain);
            if (x.end && (arm==clear || arm==sham)) {
                int old=state;
                state=0;
                if (arm==sham) state=old;
            }
        }
        rose=gain;
        prior=c;
    }
}
}
void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid,g;
    if (!(std::cin>>uid>>g)) std::abort();
    int j=parent.chosen;
    assert(j>=0 && z.w.header()[kNextAbsoluteTick]==entry_tick);
    assert(z.w.alive(j) && z.w.ids()[j]==uid);
    entry(z,j);
    isolate(z,j);
    calibrate(z,parent,j);
    for (int gap:{3,6,9}) for (int flips:{0,1}) {
        int n;
        if (!(std::cin>>n)) std::abort();
        assert(n==48+gap*3);
        witness::OfferRow tape[75]{};
        for (int k=0;k<n;++k) {
            auto& x=tape[k];
            if (!(std::cin>>x.cue>>x.flip>>x.end)) std::abort();
        }
        for (int sign:{-1,1}) for (int arm=0;arm<=witness::once;++arm) {
            std::cout<<"trial "<<gap<<' '<<flips<<' '<<sign<<' '<<arm<<'\n';
            witness::branch(z,parent,j,g,sign,arm,tape,n);
        }
    }
}
