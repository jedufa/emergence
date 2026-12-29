#include "native.hpp"

namespace {
struct Placed : d4::Environment {
    int dx,dy;
    Placed(unsigned seed,int x,int y):Environment(seed),dx(x),dy(y) {}
    bool spoiled(int site,std::uint64_t t,int risk) const {
        return Environment::spoiled(32*((site/32+dy)%32)+(site%32+dx)%32,t,risk);
    }
};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const unsigned seed=std::stoul(argv[2]),field=std::stoul(argv[3]);
    diagonal::enabled=true;
    gate::duration=span;
    d4::configure({field,true,true,0});
    for (int dy:{0,1}) for (int dx:{0,1}) {
        auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
        initialize(*z,seed,true);
        const Placed env(seed,dx,dy);
        auto w=std::make_unique<Loop>(std::string(argv[1])+"/"+std::to_string(dx+2*dy));
        gate::stats={};
        w->pool=true;
        w->mode=1;
        Test inspect;
        inspect.inspect=true;
        std::cout<<seed<<','<<field<<','<<dx<<','<<dy;
        for (int k=0;k<2;++k) {
            w->q={};
            const auto c=play(*z,env,span,144,true,inspect,*w);
            assert(c.checks==w->q.audited && w->closed);
            std::cout<<','<<c.ticks<<','<<c.active<<','<<c.births<<','<<c.decisions
                     <<','<<c.good<<','<<c.bad<<','<<c.risk;
        }
        std::cout<<','<<gate::stats.birth<<'\n';
    }
    return std::cout.flush() ? 0 : 1;
}
