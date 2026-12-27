#include "experiment.hpp"
int main(int argc,char** argv){
    using namespace internal;
    assert(argc>=5);
    int i=std::stoi(argv[1]);
    Sensor sensor{std::stoi(argv[2]),std::stoi(argv[3])};
    assert(i>=0 && i<4 && sensor.width>=1 && sensor.center>=0 && sensor.center<=128);
    auto seed=1050000013u+2111*i,host=1060000019u+2179*i;
    auto s=std::make_unique<State>(seed,Env{1,1,1,96});
    Experiment r{sensor};
    auto emit=[&](State& p,const Experiment& v,std::string name){
        std::cout<<i<<','<<seed<<','<<host<<','<<sensor.width<<','<<sensor.center<<','<<name<<','<<p.live()
          <<','<<p.m.births<<','<<p.m.breeders<<','<<p.m.mutations<<','<<v.m.t<<','<<v.m.decisions
          <<','<<v.m.bad_sites<<','<<v.m.gathers<<','<<v.m.risky_attempts<<','<<p.m.good<<','<<p.m.bad<<','<<v.m.positive<<','<<v.m.negative;
        v.a.emit();
        std::cout<<std::endl;
    };
    for(int k=1;k<=6;k++){
        r.run(*s,WorldRisk(seed,8),2400,224,31,8,intact,false);
        emit(*s,r,std::to_string(k));
    }
    auto base=transplant(*s,host,entire);
    for(int j=4;j<argc;j++){
        const int risk=std::stoi(argv[j]);
        for(int minimum:{31,60}){
            for(auto op:{intact,cut,repeat,blank}){
                Experiment a{sensor};
                auto p=std::make_unique<State>(*base);
                auto name=std::to_string(risk)+"_"+std::to_string(minimum)+"_"+std::to_string(op);
                for (int steps:{1800,5400}){
                    a.run(*p,WorldRisk(host,8),steps,risk,minimum,0,op,op==intact||op==cut);
                    emit(*p,a,name+(steps==1800?"_start":""));
                }
            }
        }
    }
}
