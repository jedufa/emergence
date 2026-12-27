// Separate total exposure, concentration in time, last exposure, and mutation.
#include "probe.hpp"

namespace {
using namespace duet;
// k is the index of a 64-tick block. 96 blocks cover 6,144 ticks.
bool exposed(const std::string& mode,int k) {
    if (mode=="pulses") return k%8 < 2;
    if (mode=="ends") return k<12 || (k>=78 && k<90);
    if (mode=="middle") return k<2 || (k>=35 && k<55) || (k>=88 && k<90);
    if (mode=="recent") return k>=66 && k<90;
    if (mode=="last") return k>=88 && k<90;
    if (mode=="front") return k<24;
    if (mode=="both") return true;
    return false;
}
struct Study {
    unsigned seed, host;
    int a, b;
    void record(State& z,const char* path,const char* phase,bool query=false) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << path;
        z.emit(phase);
        (query ? probe(z) : Probe{}).emit();
        std::cout << '\n';
    }
    void test(State& s,const char* path) const {
        auto z=transplant(s,host,entire);
        record(*z,path,"probe",true);
        z->advance({1800,1024,1024,0,1,false,false,false,true});
        record(*z,path,"transfer");
    }
    void run() const {
        auto donor=std::make_unique<State>(seed,Env{1,a,b,96});
        for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                       Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
            donor->reset();
            donor->advance(q);
        }
        record(*donor,"shared","before");
        test(*donor,"shared");
        for (const std::string mode : {"both","only_b","no_mutation","no_network","no_native",
                                       "pulses","ends","middle","recent","last","front","uniform"}) {
            auto z=std::make_unique<State>(*donor);
            z->reset();
            for (int k=0;k<96;++k) {
                const int ra = mode=="uniform" ? 256 : exposed(mode,k) ? 1024 : 0;
                Trial q{64,ra,1024,mode=="no_mutation" || mode=="no_network" ? 0 : 8,1};
                q.freeze=mode=="no_mutation";
                q.native_off=mode=="no_native";
                z->advance(q);
                if (k==7 || k==47 || k==95)
                    record(*z,mode.c_str(),k==7?"t512":k==47?"t3072":"t6144");
            }
            test(*z,mode.c_str());
            z->reset();
            z->advance({1800,1024,1024,8,1});
            record(*z,mode.c_str(),"return");
        }
    }
};
}

int main(int argc, char**) {
    if (argc>1) {
        for (const std::string mode : {"pulses","ends","middle","recent","last","front","both"})
            for (int k=0;k<96;++k) if (exposed(mode,k)) std::cout << mode << ',' << k << '\n';
        return 0;
    }
    Study s{};
    if (!(std::cin >> s.seed >> s.host >> s.a >> s.b)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
