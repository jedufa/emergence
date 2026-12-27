#include "family.hpp"

namespace {
struct Future : Habitat {
    std::uint64_t offset;
    Future(unsigned s,std::uint64_t start):Habitat(s,interleaved,2,limit,60),offset(start) {}
    bool spoiled(int site,std::uint64_t tick,int risk) const {
        assert(tick>=offset);
        return Habitat::spoiled(site,tick-offset,risk);
    }
};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    int first,stop;
    if (!(std::cin>>first>>stop) || first<0 || first>=stop || stop>16) return 2;
    std::ofstream assay(argv[1]),table(argv[2]),prefix(argv[3]);
    if (!assay || !table || !prefix) return 1;
    auto z=create(example,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    seed_policy(*z,example,Model::all,false,1);
    Family watch;
    for (int period=0;period<2;++period) {
        Habitat weather(example,period ? energy : interleaved,period ? 1 : 2,limit,60);
        for (int i=0;i<28;++i) {
            record_window(example,"near",*z,watch,weather,i<24 ? "source" : "hard",i<24 ? i+1 : i-23);
            prefix<<(period*72000+(i<24 ? (i+1)*2400 : 57600+(i-23)*3600))<<',';
            watch.report(*z,prefix);
        }
    }
    assert(z->live()==496 && z->w.header()[kNextAbsoluteTick]==144000);
    if (!std::cout.flush() || !prefix.flush()) return 1;
    for (int i=first;i<stop;++i) {
        const unsigned mild=3821000039u+9973u*i,hard=3831000051u+99991u*i;
        const Habitat env(mild,interleaved,2,limit,60);
        auto state=std::make_unique<Arena>(*z);
        auto observer=watch;
        for (int wait=0;wait<=172800;wait+=57600) {
            if (wait) {
                for (int n=0;n<24;++n) {
                    observer.q={};
                    play(*state,env,2400,144,true,Test{},observer);
                }
            }
            const auto time=state->w.header()[kNextAbsoluteTick];
            assert(!state->live() || time==unsigned(144000+wait));
            garden(*state,mild,std::to_string(wait),assay);
            const Future forecast(hard,time);
            for (string treatment:{"intact","short","third"}) {
                if (wait!=172800 && treatment!="intact") continue;
                auto w=std::make_unique<Arena>(*state);
                auto b=observer;
                b.q={};
                Test test;
                if (treatment=="short") { test.pad=true; test.keep=2; }
                if (treatment=="third") { test.replace=3; test.from=2; }
                auto r=play(*w,forecast,14400,384,true,test,b);
                table<<i<<','<<mild<<','<<hard<<','<<wait<<','<<time<<','<<state->live()<<','
                     <<treatment<<','<<r.ticks<<','<<r.active<<','<<r.decisions<<','<<r.births<<','
                     <<r.altered<<','<<b.q.paid<<'\n';
            }
            if (!table.flush() || !assay.flush()) return 1;
        }
    }
    return 0;
}
