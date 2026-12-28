// End-of-tick observations available only after the outcome. The private
// build inserts a call after the native tick and before per-agent updates.
namespace extra {
int law{};  // 0 silent, 1 active effort, 2 unsigned amount, 3 signed, 4 sign shuffle
int cut{};  // 0 intact, 1 suppress all sensor inputs, 2 replace lag 2 with 1
int observed[kCapacity]{};
long nonempty{},changed{},singletons{},eligible_ticks{};

void observe(const int* site,const int* actions,const int* intake,uint2 key) {
    if (!law) return;
    int group[kCapacity],n=0;
    for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
        const int x=intake[j];
        observed[j]=law==1 ? int(actions[j]!=0) : law==2 ? std::abs(x) : x;
        if (x) group[n++]=j;
    }
    nonempty+=n;
    singletons+=n==1;
    eligible_ticks+=n>1;
    if (law!=4 || n<2) return;
    const auto v=counter_rng32(key,0x71d38au,0,0,0);
    const int shift=1+int(high_product(v,unsigned(n-1)));
    assert(shift>=1 && shift<n);
    int balance=0;
    for (int i=0;i<n;++i) {
        const int j=group[i],p=group[(i+shift)%n];
        assert(j!=p);
        observed[j]=std::abs(intake[j])*growth::sgn(intake[p]);
        changed+=observed[j]!=intake[j];
        balance+=growth::sgn(observed[j])-growth::sgn(intake[j]);
    }
    assert(balance==0);
}
}
