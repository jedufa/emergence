// Change only the announced future rule. Each branch owns its population.
#include "../upkeep/episode.hpp"
using namespace upkeep;

int main() {
    unsigned seed;
    int start;
    if (!(std::cin>>seed>>start) || (start!=40 && start!=60)) return 2;
    const auto arm=std::to_string(start);
    auto z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    Bill bill{0,false};
    const Habitat source(seed,interleaved,2,limit,start);
    for (int i=1;i<=24;++i) {
        std::cout<<"source,";
        record_window(seed,arm,*z,bill,source,"source",i);
    }
    for (int future:{60,40}) for (int mode:{0,1,2}) {
        auto w=std::make_unique<Arena>(*z);
        auto b=bill;
        const Habitat env(seed,interleaved,2,limit,future);
        for (int part=1;part<=4;++part) {
            std::cout<<future<<',';
            if (mode<2) {
                record_window(seed,arm,*w,b,env,mode==0 ? "short":"hard",part);
            } else {
                b.q={};
                const auto t=w->w.header()[kNextAbsoluteTick];
                Test test;
                test.inspect=true;
                auto c=play(*w,env,3600,144,true,test,b);
                for (int j=0;j<kCapacity;++j) if (w->w.alive(j)) {
                    b.q.zero_width+=w->net[j].size()==0;
                    b.q.at_cap+=w->net[j].size()==6;
                }
                std::cout<<seed<<','<<arm<<",low,"<<part<<','<<t<<','
                         <<b.first_unit<<','<<b.first_deep;
                b.q.emit();
                c.emit();
            }
        }
    }
    return std::cout.flush() ? 0 : 1;
}
