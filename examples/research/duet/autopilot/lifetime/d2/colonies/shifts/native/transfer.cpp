// Temporary readout for the isolated historical bodies. All actions go through play().
namespace shifts {
using Code=std::uint64_t;
struct Row {int cue,good,decoy;};
enum Arm { full,two,clear,restore,hold_neg,hold_pos,switch_neg,switch_pos,noise,exact };
int next(Code g,int state,int cue,bool rise) {
    return (g>>(12+4*(3*state+1+cue)+2*int(rise)))&3;
}
void branch(const Arena& src,const RosterSample& parent,int j,Code g,
            int arm,int poke,const Row* tape) {
    auto z=std::make_unique<Arena>(src);
    auto meter=observer(parent);
    Offer env(parent.seed);
    for (auto& u:z->net[j].units) u.out.fill(0);
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    int state=(arm==hold_pos || arm==switch_pos);
    const bool simple=arm>=hold_neg && arm<=switch_pos;
    int prior=0,gap=0;
    bool rose=false;
    for (int t=0;t<66 && z->live();++t) {
        const auto x=tape[t];
        const int before=state;
        if (!x.cue) {
            ++gap;
            if (poke==gap || arm==restore) state^=2;
            if (arm==restore) state^=2;
        }
        const int read=state;
        const int row=simple || arm==exact ? ((state&1) ? 4:1) : int((g>>(3*state))&7);
        interrupt::Table{row,0}.express(policy,j,0);
        decision(*z,*meter,env,j,x.cue,x.good);
        const int c=live_score.features[8]/16;
        assert(c==x.cue);
        const bool ate=gate::action[j]==5;
        const bool gain=gate::ready[j]>gate::before[j];
        const bool supplied=arm==noise && ate && c ? x.decoy : gain;
        if (z->live()) {
            if (simple) {
                if (c && ate && !gain) state^=1;
                if (!c && arm>=switch_neg) state^=1;
            } else if (arm==exact) {
                if (c && ate && !gain) state^=3;
                if (!c) state^=state>>1;
            } else {
                if (arm==two) state=t==0 ? 0 : next(g,0,prior,rose);
                state=next(g,state,c,supplied);
                if (!c && arm==clear) state=0;
            }
        }
        std::cout<<"memory "<<before<<' '<<read<<' '<<row<<' '<<gain<<' '
                 <<supplied<<' '<<state<<'\n';
        rose=gain;
        prior=c;
        if (poke && gap==poke && c) break;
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
    for (int program:{0,1}) for (int sign:{-1,1}) for (int mode:{0,1}) {
        shifts::Row tape[66]{};
        for (auto& x:tape) if (!(std::cin>>x.cue>>x.good>>x.decoy)) std::abort();
        for (int id=0;id<=shifts::exact+12;++id) {
            const int poke=id>shifts::exact ? id-shifts::exact : 0;
            const int arm=poke ? shifts::full : id;
            std::cout<<"trial "<<program<<' '<<sign<<' '<<mode<<' '<<arm<<' '<<poke<<'\n';
            shifts::branch(z,parent,j,g,arm,poke,tape);
        }
    }
}
