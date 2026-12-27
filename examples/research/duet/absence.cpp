// Preservation under withdrawal of one or both selection pressures.
#include "probe.hpp"

namespace {
using namespace duet;
struct Study {
    unsigned seed, host;
    int a, b;
    void record(State& s, const char* path, const char* step, bool read=false) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << path;
        s.emit(step);
        (read ? probe(s) : Probe{}).emit();
        std::cout << '\n';
    }
    void test(State& s, const char* path) const {
        auto z = transplant(s,host,entire);
        record(*z,path,"probe",true);
        z->advance({1800,1024,1024,0,1,false,false,false,true});
        record(*z,path,"transfer");
    }
    void run() const {
        auto donor = std::make_unique<State>(seed,Env{1,a,b,96});
        for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                       Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
            donor->reset();
            donor->advance(q);
        }
        record(*donor,"shared","before");
        test(*donor,"shared");
        for (const std::string mode : {"both","only_b","only_a","neither","no_mutation",
                                       "uniform","front","pulses"}) {
            auto z = std::make_unique<State>(*donor);
            const auto path = mode.c_str();
            const bool freeze = mode=="no_mutation";
            const int rb = (mode=="only_a" || mode=="neither") ? 0 : 1024;
            z->reset();
            for (int k = 0; k < 12; ++k) {
                for (int t = 0; t < 2; ++t) {
                    const bool full = mode=="both" || mode=="only_a" ||
                        (mode=="front" && k<3) || (mode=="pulses" && !t);
                    const int ra = mode=="uniform" ? 256 : full ? 1024 : 0;
                    z->advance({t?384:128,ra,rb,freeze?0:8,1,false,false,false,freeze});
                }
                if (k==0 || k==5 || k==11)
                    record(*z,path,k==0?"t512":k==5?"t3072":"t6144");
            }
            test(*z,path);
            z->reset();
            z->advance({1800,1024,1024,8,1});
            record(*z,path,"return");
        }
    }
};
}

int main() {
    Study s{};
    if (!(std::cin >> s.seed >> s.host >> s.a >> s.b)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
