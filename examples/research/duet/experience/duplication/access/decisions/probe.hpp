// Inside inspect_choice, after site update and before charging.
static_assert(!(memory::mask & kRandomTies));
int native[kActions]={};
for (int a=1;a<kActions;++a) {
    auto winner=[&](int bonus) {
        int bias[kActions];
        std::fill_n(bias,kActions,-(1<<22));
        bias[0]=0;
        bias[a]=bonus;
        const int action=controller_action(row,j,memory::mask,key,0,bias);
        assert(action==0 || action==a);
        return action;
    };
    int lo=-(1<<20),hi=1<<20;
    assert(winner(lo)==0 && winner(hi)==a);
    while (lo+1<hi) {
        const int mid=lo+(hi-lo)/2;
        if (winner(mid)==a) hi=mid;
        else lo=mid;
    }
    assert(winner(lo)==0 && winner(hi)==a);
    native[a]=1-hi;
}
int best=0;
for (int k=0;k<kActions;++k) {
    std::cerr<<(k==0 ? ',' : ' ')<<native[k];
    if (native[k]+motor[k]>native[best]+motor[best]) best=k;
}
assert(best==chosen);
