// An origin contains shared histories, matched hosts and separate donor paths.
#include "probe.hpp"

namespace {
using namespace duet;
struct Origin {
    unsigned seed, host;
    int a, b;
    int lag, gain, mu, extent;
    std::unique_ptr<State> base() const {
        return std::make_unique<State>(seed,Env{lag,a,b,gain});
    }
    void emit(State& x, const char* name, bool query = false, bool feedback = true) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << n << ','
                  << lag << ',' << gain << ',' << mu << ',' << extent;
        x.emit(name);
        (query ? probe(x,feedback) : Probe{}).emit();
        std::cout << '\n';
    }
    void phase(State& s, int ticks, int ra, int rb, const char* name) const {
        s.reset();
        s.advance({ticks,ra,rb,mu,1});
        emit(s,name);
    }
    void host_test(State& s, const char* name, int mask=entire, int noise=0, int da=0, int db=0,
                   int ra=1024, int rb=1024, int cleanup=1, bool feedback=true) const {
        auto z = transplant(s,host,mask);
        z->advance({1800,ra,rb,0,cleanup,noise==1,noise==2,!feedback,true,da,db});
        emit(*z,name);
    }
    void perform() const {
        auto donor = base();
        phase(*donor,3600,256,0,"warm");
        phase(*donor,2400,640,0,"first");
        auto early = transplant(*donor,host,entire);
        emit(*early,"early_probe",true);
        host_test(*donor,"early_a",entire,0,0,0,1024,0);
        host_test(*donor,"early_both");
        auto alone = std::make_unique<State>(*donor);
        phase(*donor,3000,576,288,"add");
        phase(*donor,3000,704,576,"rise");
        phase(*donor,2400,1024,1024,"hard");
        auto late = transplant(*donor,host,entire);
        emit(*late,"late_probe",true);
        emit(*late,"no_feedback_probe",true,false);
        auto only = transplant(*donor,host,circuit);
        emit(*only,"circuit_probe",true);
        host_test(*donor,"intact");
        host_test(*donor,"noise_a",entire,1);
        host_test(*donor,"noise_b",entire,2);
        host_test(*donor,"cut",entire,0,0,0,1024,1024,1,false);
        host_test(*donor,"circuit",circuit);
        host_test(*donor,"with_policy",circuit|policy);
        host_test(*donor,"with_traits",circuit|traits);
        host_test(*donor,"native",policy|traits);
        host_test(*donor,"late_a",entire,0,0,0,1024,0);
        if (!extent) return;
        host_test(*donor,"late_b",entire,0,0,0,0,1024);
        host_test(*donor,"a_short",entire,0,-1);
        host_test(*donor,"a_long",entire,0,1);
        host_test(*donor,"b_short",entire,0,0,-1);
        host_test(*donor,"b_long",entire,0,0,1);
        host_test(*donor,"fourth",entire,0,0,0,1024,1024,4);
        host_test(*donor,"ordinary",entire,0,0,0,1024,1024,0);
        phase(*alone,3000,576,0,"alone_add");
        phase(*alone,3000,704,0,"alone_rise");
        phase(*alone,2400,1024,0,"alone_hard");
        auto first = transplant(*alone,host,entire);
        emit(*first,"alone_probe",true);
        host_test(*alone,"alone_a",entire,0,0,0,1024,0);
        host_test(*alone,"alone_both");
        auto both = base();
        phase(*both,3600,128,128,"both_warm");
        phase(*both,2400,288,288,"both_first");
        phase(*both,3000,448,448,"both_add");
        phase(*both,3000,704,576,"both_rise");
        phase(*both,2400,1024,1024,"both_hard");
        auto simultaneous = transplant(*both,host,entire);
        emit(*simultaneous,"both_probe",true);
        host_test(*both,"both_transfer");
    }
};
}

int main() {
    Origin o{};
    if (!(std::cin >> o.seed >> o.host >> o.a >> o.b >> o.lag >> o.gain >> o.mu >> o.extent))
        return 2;
    o.perform();
    return std::cout.flush() ? 0 : 1;
}
