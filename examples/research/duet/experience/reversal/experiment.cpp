// Matched schedule switches in strict W32. All endpoints reflect complete
// B or A phases with the clock, census and working state carried in place.
#include "trace.hpp"

namespace {
constexpr int kBad=5, window=1600, duration=15*window, transfer=2400;
static_assert(window%32==0 && transfer%32==0);

struct Experiment {
    unsigned seed,host;

    void write(const std::string& arm,int epoch,char climate,const std::string& mode,
               State& z,const Totals& q) const {
        long diffs=0,positive=0,negative=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const Orientation o(z.agents[j].g);
            diffs+=o.difference;
            positive+=o.direction>0;
            negative+=o.direction<0;
        }
        std::cout << "W," << seed << ',' << host << ',' << arm << ',' << epoch << ','
                  << climate << ',' << mode << ',' << diffs << ',' << positive << ',' << negative;
        q.emit(z,true);
    }

    void challenge(Source& donor,const std::string& name) const {
        std::unique_ptr<State> founders;
        if (donor.live()) {
            founders=transplant(donor,host,entire);
            at_thirty(*founders,false);
            for (const auto& a:founders->agents) assert(a.h==Hidden{});
        }
        for (char c:{'A','B'}) for (auto op:{normal,duplicate}) {
            const auto label=op==normal ? "intact" : "same";
            if (!founders) {
                write(name,0,c,label,donor,{});
                continue;
            }
            auto garden=std::make_unique<State>(*founders);
            Run r(ranked);
            r.play(*garden,Season{host,c=='A'},transfer,kBad,0,60,op,op==normal);
            write(name,0,c,label,*garden,r.q);
        }
    }

    void phase(Source& z,Run& r,const std::string& path,Change op=normal) const {
        const bool trace=path[0]=='A';
        z.mark(trace);
        const char c=path.back();
        for (int i=1;i<=duration/window;++i) {
            r.play(z,Season{seed,c=='A'},window,kBad,8,60,op,true);
            write(path,i,c,"live",z,r.q);
        }
        if (trace) {
            z.record(seed,path);
            challenge(z,path);
        }
    }

    void run() const {
        for (const std::string path:{"cutA","cutB","B"}) {
            auto control=std::make_unique<Source>(seed);
            Run r(ranked);
            phase(*control,r,path,path=="B" ? normal : disconnect);
        }
        auto z=std::make_unique<Source>(seed);
        Run r(ranked);
        phase(*z,r,"A");
        auto fork=[&](const std::string& tag) {
            auto copy=std::make_unique<Source>(*z);
            auto history=std::make_unique<Run>(r);
            phase(*copy,*history,tag);
        };
        fork("AA");
        phase(*z,r,"AB");
        fork("ABB");
        phase(*z,r,"ABA");
    }
};
}
#ifndef REVERSAL_TEST
int main() {
    Experiment study{};
    if (!(std::cin>>study.seed>>study.host) || study.seed==study.host) return 2;
    study.run();
    return std::cout.flush() ? 0 : 1;
}
#endif
