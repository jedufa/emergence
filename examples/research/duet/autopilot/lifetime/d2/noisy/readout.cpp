// Included only in the disposable CPU observer. The actuator sees scent
// and the sign of a private state, never the quality or error mask.
namespace confidence {
enum Arm { k1, k2, k3, collapse, sham, coin };
struct OfferRow { int cue, flip, fair; };

void run(const Arena& source,const RosterSample& parent,int j,const int* rule,
         int initial,Arm arm,const OfferRow* offers) {
    auto z=std::make_unique<Arena>(source);
    auto w=observer(parent);
    Offer env(parent.seed);
    static_assert(kFeatures==16 && kActions==7);
    for (auto& u:z->net[j].units) u.out.fill(0);
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    int state=1;
    std::cout<<"branch "<<initial<<' '<<int(arm)<<'\n';
    for (int t=0;t<60 && z->live();++t) {
        const int before=state, sign=before>0 ? 1 : -1;
        policy[expressed_policy_index(0,2,j)]=std::uint8_t(-2*sign);
        policy[expressed_policy_index(5,2,j)]=std::uint8_t(2*sign);
        const auto row=offers[t];
        const int target=t>=20 && t<40 ? -initial : initial;
        const bool good=arm==coin ? bool(row.fair) : ((row.cue==target)!=bool(row.flip));
        decision(*z,*w,env,j,row.cue,good);
        const bool take=gate::action[j]==5;
        assert(take==(sign*live_score.features[8]>0) && gate::action[j]==5*take);
        assert(live_score.scores[5*take]==32 && live_score.scores[5*!take]==-32);
        int feedback=-1,written=0;
        if (take && z->live()) {
            feedback=gate::ready[j]>gate::before[j];
            written=sign*rule[2*(std::abs(state)-1)+feedback];
            state=written;
            if (arm==sham || arm==collapse)
                state=arm==collapse ? (written>0 ? 1 : -1) : written;
        }
        std::cout<<"state "<<before<<' '<<feedback<<' '<<written<<' '<<state<<'\n';
    }
}
}

void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    int rules[3][6]{};
    if (!(std::cin>>uid)) std::abort();
    for (int k=1;k<=3;++k) for (int i=0;i<2*k;++i) {
        int& cell=rules[k-1][i];
        if (!(std::cin>>cell) || cell==0 || cell < -k || cell>k) std::abort();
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
    for (int trial=0;trial<16;++trial) {
        confidence::OfferRow offers[60]{};
        for (auto& row:offers) {
            if (!(std::cin>>row.cue>>row.flip>>row.fair)) std::abort();
            assert(std::abs(row.cue)==1 && unsigned(row.flip)<=1 && unsigned(row.fair)<=1);
        }
        std::cout<<"trial "<<trial<<'\n';
        for (int initial:{-1,1}) for (int a=confidence::k1;a<=confidence::coin;++a)
            confidence::run(z,parent,j,rules[a<3 ? a : 1],initial,confidence::Arm(a),offers);
    }
}
