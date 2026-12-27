#include "setup.hpp"
using namespace draw;
int main() {
    for (int i=0;i<32;++i) for (int mode:{0,1,2}) for (bool split:{false,true}) {
        unsigned key=1050000013u+i*2111u;
        auto z=create(key,bare,true,false,Rule{0,6,24,24,8,false,false,0});
        Start c=seed_policy(*z,key,Model(mode),split,4);
        Tracker t(128);
        Habitat env(key,interleaved,2,limit,60);
        auto r=play(*z,env,2400,144,true,Test{},t);
        // -1 when the initialization did not use this diagnostic draw.
        std::cout<<key<<','<<mode<<','<<int(split)<<','<<(mode==Model::all ? -1 : c.food)<<','<<(mode==Model::single ? c.energy : -1)<<','<<t.grand
                 <<','<<t.two<<','<<t.first<<','<<r.active<<','<<r.births<<','<<r.ticks<<std::endl;
    }
}
