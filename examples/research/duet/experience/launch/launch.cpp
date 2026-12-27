#include "start.hpp"
using namespace launch;
int main() {
    unsigned seed;
    int full;
    if (!(std::cin>>seed>>full) || (full!=0 && full!=1)) return 2;
    const Habitat env(seed,energy,1,1023,60);
    for (int p:{bare,random_weights,forager}) for (int low:{0,1}) for (int spread:{0,1}) {
        auto z=create(seed,p,low,spread);
        Ancestry a;
        auto measure=[&](int i) {
            const auto o=play(*z,env,i<=24 ? 2400 : 3600,i<=24 ? 144 : 384,true,Test{},a);
            std::cout << seed << ',' << p << ',' << low << ',' << spread << ',' << i
                      << ',' << a.first_tick << ',' << a.first_parent_birth << ',' << a.first_grow
                      << ',' << a.first_memory << ',' << a.founder_pairs << ',' << a.longest;
            o.emit();
        };
        measure(1);
        assert(a.born==z->m.births && bool(a.first_parent_birth)==bool(z->m.breeders));
        if (full && p!=forager && !low && !spread)
            for (int i=2;i<=28;++i) measure(i);
    }
    return std::cout.flush() ? 0 : 1;
}
