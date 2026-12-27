#include "clock.hpp"
using namespace sparse;
int main() {
    unsigned seed;
    int spread,span,bias,gain,mild,ticks;
    while (std::cin>>seed>>spread>>span>>bias>>gain>>mild>>ticks) {
        auto z=create(seed,forager,true,spread);
        const auto f=scramble(*z,seed,span,bias,0,gain);
        const Habitat env(seed,energy,1,1023,60);
        Ancestry a;
        auto measure=[&](int i,int duration,int risk) {
            auto o=play(*z,env,duration,risk,true,Test{},a);
            std::cout << seed << ',' << spread << ',' << span << ',' << bias << ',' << gain
                      << ',' << mild << ',' << ticks << ',' << f.rest_food << ',' << f.adjacent
                      << ',' << i << ',' << a.longest;
            o.emit();
        };
        for (int t=0;t<ticks;t+=2400) measure(1+t/2400,2400,mild);
        if (ticks>=28800) measure(100,7200,384);
        std::cout.flush();
    }
}
