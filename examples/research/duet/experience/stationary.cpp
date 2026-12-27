// Omit the rising risk schedule. No new mutation during host measurement.
#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        assert(length==8 && mu==8);
        WorldRisk risk(seed,length),recipient(host,length);
        const Economy economy{30,true,15};
        for (std::string path : {"ramp","mild","flat","hard","repeat"}) {
            auto z=std::make_unique<State>(seed,Env{1,1,1,96});
            Rig r{};
            auto emit=[&](State& q,const Rig& rig,std::string label) {
                record(q,rig,(path+"_"+label).c_str());
            };
            for (int level:{128,224,288,320,352,384}) {
                const int cutoff=path=="ramp"?level:path=="mild"?224:path=="hard"?384:283;
                r.play(*z,risk,2400,cutoff,mu,path=="repeat"?last_only:own,false,
                       0,false,4,31,economy,centered_pair);
                // Label by phase boundary, even under constant risk.
                emit(*z,r,std::to_string(level));
            }
            auto garden=transplant(*z,host,entire);
            for (auto mode : {own,last_only}) {
                auto p=std::make_unique<State>(*garden);
                Rig rig{};
                for (int step=0;step<2;++step) {
                    rig.play(*p,recipient,step?5400:1800,384,0,mode,true,0,false,4,31,economy,centered_pair);
                    emit(*p,rig,std::string(mode==own?"own":"last")+(step?"":"_start"));
                }
            }
        }
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
