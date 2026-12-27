// Prospective two-schedule comparison. One pair of seeds per invocation.
#include "schedule.hpp"

int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.a>>s.b)) return 2;
    for (const auto* schedule : {&transport,&both_hold}) {
        auto fresh=s.train(*schedule);
        s.test(*fresh,*schedule,"flux",0);
        s.test(*fresh,*schedule,"on",8);
        if (schedule==&transport) continue;
        s.test(*fresh,*schedule,"noise_a",0,1);
        s.test(*fresh,*schedule,"noise_b",0,2);
        s.test(*fresh,*schedule,"cut",0,3);
        s.test(*fresh,*schedule,"a1",0,0,-1);
        s.test(*fresh,*schedule,"a3",0,0,1);
        s.test(*fresh,*schedule,"b0",0,0,0,-1);
        s.test(*fresh,*schedule,"b2",0,0,0,1);
        s.test(*fresh,*schedule,"on_noise_a",8,1);
        s.test(*fresh,*schedule,"on_noise_b",8,2);
    }
    return std::cout.flush() ? 0 : 1;
}
