// A separate binary, no offspring or mutation. Only the diagnostic policy is supplied.
#include "native.hpp"

namespace {
constexpr unsigned fixture=3957669562u;
constexpr int horizon=128;
enum Policy { rest_only, gather_only, pulse, east8, east16, wait_stock, seek_stock,
              leave_loss, sham_loss, stock_loss, stock_sham, policy_count };
constexpr const char* names[]={"rest","gather","pulse","east8","east16","wait","seek",
                               "loss","sham","seek_loss","seek_sham"};

void isolate(Arena& z,int j) {
    auto& w=z.w;
    auto* used=field<std::uint16_t>(w.row,kOccupancyOffset);
    auto* live=field<std::uint32_t>(w.row,kAliveWordsOffset);
    assert(w.alive(j) && z.live()==kInitialPopulation && !z.net[j].size());
    for (int k=0;k<kCapacity;++k) if (k!=j && w.alive(k)) {
        used[w.positions()[k]]=kEmpty;
        clear_alive(live,k);
    }
    // Same removal accounting as the lifetime probe. No death on the test tape.
    w.header()[kDeathCount]+=kInitialPopulation-1;
    w.header()[kActiveCount]=1;
    assert(std::count(used,used+kSites,kEmpty)==kSites-1 && used[w.positions()[j]]==j);
}

struct Reference {
    int j,risk,policy;
    int fee[kCapacity]{};
    bool leave{};
    int moves{},cost{},below{},recoveries{},contacts{},negative{},expected{},origin{};
    bool depleted{};
    void birth(Arena&,int,const LifecycleEventRow&,uint2) { std::abort(); }

    void charge(Arena& z,uint2,int* scores) {
        auto& w=z.w;
        int* s=scores+kActions*j;
        std::fill_n(s,kActions,0);
        const auto t=w.header()[kNextAbsoluteTick];
        origin=w.positions()[j];
        gate::before[j]=field<std::int16_t>(w.row,kEnergyOffset)[j];
        gate::fee[j]=0;
        // The only nonzero native weight, when enabled, is +1 on feature 3
        // for gathering. Stock/4 - 16 + 7 > 0 exactly at stock >= 40.
        if (leave || (policy==east8 && t%8==7) || (policy==east16 && t%16==15))
            expected=2;
        else if (policy==wait_stock || policy==seek_stock || policy>=stock_loss) {
            expected=-1;
            s[5]=7;
            if (policy!=wait_stock) { s[2]=1; ++s[5]; }
            return;
        } else expected=policy==rest_only || (policy==pulse && t%48>=24) ? 0 : 5;
        s[expected]=1024;
    }

    void after(Arena& z,std::uint64_t t) {
        auto& w=z.w;
        const int a=gate::action[j],amount=gate::amount[j];
        const int stock=field<std::uint16_t>(w.row,kResourceOffset)[origin]+std::abs(amount);
        if (expected==-1) expected=stock>=40 ? 5 : (policy==wait_stock ? 0 : 2);
        assert(a==expected && (a==0 || a==2 || a==5));
        assert(w.positions()[j]==movement_target(origin,a));
        if (a==2) { ++moves; cost+=1+movement_debit(w.row,j,nullptr); }
        below+=stock<32;
        // Count only in-place returns above 40 after depletion below 32.
        if (depleted && stock>=40) { ++recoveries; depleted=false; }
        if (stock-std::abs(amount)<32) depleted=true;
        if (a==2) depleted=false;

        leave=false;
        if (a!=5 || !w.alive(j)) return;
        ++contacts;
        negative+=amount<0;
        if (policy==leave_loss || policy==stock_loss)
            leave=gate::ready[j]<gate::before[j];
        if (policy==sham_loss || policy==stock_sham) {
            // Independent quality at the *same* site/time and absolute uptake.
            // Only the diagnostic switch uses the decoy. All bills and actual
            // poisoning, including lethal outcomes, remain on the factual tape.
            auto c=d4::current;
            auto alt=c;
            alt.field^=0x80000000u;
            d4::configure(alt);
            const bool bad=d4::Environment(fixture^0x80000000u).spoiled(origin,t,risk);
            d4::configure(c);
            leave=(bad ? -1 : 1)*std::abs(amount)-1<0;
        }
    }
};

void test_case(const Arena& source,int j,int arm,int risk,int policy) {
    auto model=std::make_unique<Arena>(source);
    auto& z=*model;
    auto& w=z.w;
    const unsigned key=0xd4ca1000u+257u*j;
    d4::configure({key,bool(arm&1),bool(arm&2),arm&4 ? 64u : 0u});
    auto* weights=field<std::int32_t>(w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a) for (int f=0;f<kFeatures/4;++f)
        weights[expressed_policy_index(a,f,j)]=0;
    if (policy==wait_stock || policy==seek_stock || policy>=stock_loss)
        weights[expressed_policy_index(5,0,j)]=1<<24;
    gate::stats={};
    Reference ref{j,risk,policy};
    const int initial=field<std::int16_t>(w.row,kHealthOffset)[j];
    const auto c=play(z,d4::Environment(fixture),horizon,risk,false,Test{},ref);
    const int energy=field<std::int16_t>(w.row,kEnergyOffset)[j];
    const int health=field<std::int16_t>(w.row,kHealthOffset)[j];
    assert(c.decisions==c.ticks && c.ticks==gate::stats.checked && !c.births &&
           !w.header()[kMutationCount] && !w.header()[kBirthCount]);
    assert(energy==30+c.earned-c.lost-c.gathers-ref.cost && health<=initial);
    std::cout<<arm<<','<<risk<<','<<j<<','<<key<<','<<field<std::uint16_t>(source.w.row,kPositionOffset)[j]<<','<<names[policy]
             <<','<<c.ticks<<','<<c.active<<','<<c.gathers<<','<<ref.moves<<','<<ref.cost
             <<','<<c.earned<<','<<c.lost<<','<<energy<<','<<health<<','<<initial-health
             <<','<<ref.contacts<<','<<ref.negative<<','<<ref.below<<','<<ref.recoveries<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    const int arm=std::stoi(argv[1]),risk=std::stoi(argv[2]);
    assert(arm>=0 && arm<8 && (risk==144 || risk==384));
    d4::configure({});
    auto start=create(fixture,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*start,fixture,true);
    for (int j=0;j<64;++j) {
        auto alone=std::make_unique<Arena>(*start);
        isolate(*alone,j);
        for (int p=0;p<policy_count;++p) test_case(*alone,j,arm,risk,p);
    }
    return std::cout.flush() ? 0 : 1;
}
