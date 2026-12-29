// Included only in the temporary reference build. Test a scratch byte
// buffer with nonzero energy weights. No agents or time evolution.
namespace pricing {
int period{}, offset{};

void check_debit() {
    alignas(64) std::uint8_t bytes[kStateBytes]{};
    auto& balance=field<std::int16_t>(bytes,kEnergyOffset)[0];
    auto* policy=field<std::int32_t>(bytes,kExpressedPolicyOffset);
    constexpr int weights[7]={-128,-127,-1,0,1,2,127};
    for (int a=0;a<7;++a)
        policy[expressed_policy_index(a,0,0)]=int(std::uint8_t(weights[a]))<<8;
    for (int b=1;b<=32767;++b) for (int due:{1,2}) {
        balance=b;
        int scores[7]={1,2,3,4,5,6,7};
        upkeep::debit(bytes,0,scores,due);
        assert(balance==b-due);
        const int expected=std::min(127,b/8-16);
        const int observed=std::min(127,std::max(0,b-due)/8-16);
        for (int a=0;a<7;++a)
            assert(scores[a]+weights[a]*observed==a+1+weights[a]*expected);
    }
}
}
