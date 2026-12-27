// Selected reciprocal survivor only. Both histories are replayed from seed.
#include "matched.hpp"
#include <numeric>

namespace {
constexpr unsigned selected=3810240179u;

struct Group {
    Birth trace{false};
    std::unique_ptr<Arena> world=founders(selected,trace);
    explicit Group(const string& mode,bool report) {
        Irregular schedule(selected,mode=="one" ? Timing::one : Timing::two);
        Test t;
        t.inspect=true;
        for (int i=1;i<=24;++i) {
            if (report) {
                std::cout << selected << ',' << mode << ",base,0,source," << i;
                record(*world,trace,schedule,true,i,t,matched);
            } else {
                play(*world,schedule,2400,144,true,t,trace);
                trace.audit(*world);
            }
        }
        assert(world->w.header()[kNextAbsoluteTick]==57600 && world->live()==kCapacity);
    }
};

using Ordering=std::array<int,kCapacity>;
Ordering order(int repeat) {
    Ordering v{};
    std::iota(v.begin(),v.end(),0);
    if (repeat>=0)
        for (int i=kCapacity-1;i>0;--i) {
            const auto draw=counter_rng32({selected,1u},0x71d2a2u,repeat,i,0);
            std::swap(v[i],v[high_product(draw,i+1)]);
        }
    auto check=v;
    std::sort(check.begin(),check.end());
    for (int i=0;i<kCapacity;++i) assert(check[i]==i);
    return v;
}

void transplant(Arena& w,const Arena& donor,const Ordering& ids,bool self) {
    for (int j=0;j<kCapacity;++j) {
        const auto old=w.net[j].h;
        const auto& g=donor.genes[ids[j]];
        for (int k:{0,1}) w.genes[j].copy[k]=g.copy[k];
        auto& net=w.net[j];
        net.express(w.genes[j],false);
        if (net.size()) w.record[j].replay(net,limit,net.h.data(),128);
        if (self) assert(net.h==old);
    }
}

void experiment(const string& recipient) {
    Group home(recipient,true),away(recipient=="one" ? "two" : "one",false);
    for (string treatment:{"self","within","across"}) {
        const bool self=treatment=="self";
        for (int trial=0;trial<(self ? 1 : 4);++trial) {
            const auto mapping=order(self ? -1 : trial);
            auto altered=std::make_unique<Arena>(*home.world);
            transplant(*altered,treatment=="across" ? *away.world : *home.world,mapping,self);
            home.trace.audit(*altered);
            for (string future:{"one","two"}) {
                auto projected=std::make_unique<Arena>(*altered);
                auto trace=home.trace;
                Irregular weather(selected,future=="one" ? Timing::one : Timing::two,true);
                Test t;
                t.inspect=true;
                for (int part=1;part<=4;++part) {
                    std::cout << selected << ',' << recipient << ',' << treatment << ','
                              << trial << ',' << future << ',' << part;
                    // Identical at the start of either future. Never inspect a
                    // surviving subset at the end of the challenge in its place.
                    matched(*projected,true,part==1 ? 24 : 0);
                    record(*projected,trace,weather,false,part,t);
                }
            }
        }
    }
}
}

int main() {
    string exposure;
    if (!(std::cin>>exposure) || (exposure!="one" && exposure!="two")) return 2;
    experiment(exposure);
    return std::cout.flush() ? 0 : 1;
}
