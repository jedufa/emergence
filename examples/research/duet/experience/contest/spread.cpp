// Is the inherited chromosome itself favored when introduced at low frequency?
#include "contest.hpp"

namespace {
using namespace contest;
struct Group {
    const char* name;
    int count,rare,resident;
    bool single=false;
};
constexpr Group arms[]={
    {"rare",16,evolved,none},
    {"marker",16,none,none},
    {"single",32,evolved,none,true},
    {"single_marker",32,none,none,true},
    {"equal",128,evolved,none},
    {"equal_marker",128,none,none},
    {"reverse",16,none,evolved},
    {"resident",16,evolved,evolved},
    {"linked",16,evolved,severed},
    {"cut",16,severed,severed}
};

struct SpreadTrial {
    unsigned seed,host;
    int test;
    void play() const {
        auto src=source(seed);
        assert(src->live());
        auto garden=transplant(*src,host,circuit);
        Arrangement plan(*garden);
        for (int period:{1,8,32}) {
            if (test && period!=8) continue;
            const WorldRisk env(host,period);
            // Three blank populations with different inert markers must
            // have identical world states and circuit activity at all censuses.
            auto neutral=std::make_unique<std::array<World,3>>(
                std::array<World,3>{garden->w,garden->w,garden->w});
            for (auto arm:arms) {
                auto p=std::make_unique<State>(*garden);
                plan.assign(*p,arm.count,arm.rare,arm.resident,arm.single);
                Run r(cfg);
                int t=0,j=0;
                for (int steps:{0,600,1200,1800}) {
                    if (steps) r.play(*p,env,steps,224,0,31);
                    t+=steps;
                    Stats census(*p);
                    assert(steps || census.marked==arm.count*(arm.single ? 1 : 2));
                    if (steps && arm.rare==none && arm.resident==none) {
                        auto& reference=(*neutral)[j++];
                        if (arm.count==16) reference=p->w;
                        assert(!std::memcmp(reference.row,p->w.row,kStateBytes));
                        assert(!r.q.changed && !census.exact);
                    }
                    std::cout << seed << ',' << host << ',' << n << ',' << test << ',' << period
                              << ',' << arm.name << ',' << t;
                    census.print();
                    r.q.emit(*p);
                }
            }
        }
    }
};
}
int main() {
    SpreadTrial t{};
    if (!(std::cin>>t.seed>>t.host>>t.test) || t.host==t.seed) return 2;
    t.play();
    return std::cout.flush() ? 0 : 1;
}
