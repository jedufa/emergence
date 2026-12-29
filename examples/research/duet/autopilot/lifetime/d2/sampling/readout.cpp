// Included only in disposable CPU observers. This controller never reads
// the clock, future offers, physiology or administrative quality indicator.
namespace sampling {
enum Arm { full, one_step, no_bit, reset, sham, retry3 };
constexpr int waits[]{0,1,2,3,4,5,6,7,8,12,16,96};

struct Clock {
    int bit{},left{},digits{};

    explicit Clock(int code) : left(waits[code%12]),digits(code/12) {}

    void express(std::int32_t* policy,int j) const {
        const int gather=left ? -1 : 1;
        policy[expressed_policy_index(0,0,j)]=std::uint8_t(-gather);
        policy[expressed_policy_index(5,0,j)]=std::uint8_t(gather);
    }

    void update(bool gain,Arm arm) {
        if (arm==retry3) {
            left=gain ? 0 : 3;
            return;
        }
        int q=digits;
        for (int i=0;i<2*bit+gain;++i) q/=24;
        left=waits[q%12];
        bit=(q/12)%2;
    }
};

void run(const Arena& source,const RosterSample& parent,int j,int code,
         int initial,Arm arm,const int* quality) {
    auto z=std::make_unique<Arena>(source);
    auto w=observer(parent);
    Offer env(parent.seed);
    static_assert(kFeatures==16 && kActions==7);
    for (auto& u:z->net[j].units) u.out.fill(0);
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        for (int f=0;f<kFeatures/4;++f)
            policy[expressed_policy_index(a,f,j)]=0;
    Clock clock(code);
    std::cout<<"branch "<<initial<<' '<<int(arm)<<'\n';
    for (int t=0;t<96 && z->live();++t) {
        const int prior=clock.bit,pending=clock.left;
        clock.express(policy,j);
        decision(*z,*w,env,j,1,quality[t]==initial);
        const bool take=gate::action[j]==5;
        assert(take==(pending==0) && gate::action[j]==5*take);
        assert(live_score.scores[5*take]==32 && live_score.scores[5*!take]==-32);
        int feedback=-1,written=-1;
        bool intervene=false;
        if (z->live()) {
            if (take) {
                feedback=gate::ready[j]>gate::before[j];
                clock.update(feedback,arm);
                written=clock.bit;
                intervene=arm==reset || arm==sham;
                if (intervene) clock.bit=arm==reset ? 0 : written;
            } else {
                --clock.left;
            }
        }
        std::cout<<"clock "<<prior<<' '<<pending<<' '<<feedback<<' '<<written<<' '
                 <<intervene<<' '<<clock.bit<<' '<<clock.left<<'\n';
    }
}
}

void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    int codes[3]{};
    if (!(std::cin>>uid)) std::abort();
    for (int& code:codes)
        if (!(std::cin>>code) || code<0 || code>=12*24*24*24*24) std::abort();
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
    for (int trial=0;trial<17;++trial) {
        int quality[96];
        for (int& q:quality) if (!(std::cin>>q) || (q!=1 && q!=-1)) std::abort();
        assert(quality[0]==1);
        std::cout<<"trial "<<trial<<'\n';
        for (int initial:{-1,1}) for (int a=sampling::full;a<=sampling::retry3;++a)
            sampling::run(z,parent,j,codes[a<3 ? a : 0],initial,sampling::Arm(a),quality);
    }
}
