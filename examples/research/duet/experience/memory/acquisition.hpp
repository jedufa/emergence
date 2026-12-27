#pragma once
#include "cell.hpp"

namespace {
using namespace memory;
static_assert(n==2);
constexpr Config cfg{1023,0,0,1,1,2,7,1,1};

void report(unsigned seed,unsigned host,const std::string& stage,State& z,Run& run) {
    long connected=0,carry=0,opposing=0,motor=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& g=z.agents[j].g;
        const auto delta=differences(cfg,g);
        for (int i=0;i<n;++i) {
            const int link=cfg.incoming(g,i,1-i);
            connected+=link!=0;
            carry+=link && g.get(1-i);
            if (!delta[i]) continue;
            ++opposing;
            bool varied=false;
            for (int k=1;k<kActions;++k) varied|=g.get(out+k*n+i)!=g.get(out+i);
            motor+=varied;
        }
    }
    assert(motor<=opposing && opposing<=carry && carry<=connected && connected<=z.live());
    std::cout << seed << ',' << host << ',' << n << ',' << stage << ',' << connected
              << ',' << carry << ',' << opposing << ',' << motor;
    run.q.emit(z,true);
}
}
