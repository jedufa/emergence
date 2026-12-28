#include "../unselected/sample.cpp"
namespace {
struct RosterSample : Sample {
    using Sample::Sample;
    std::ostringstream roster;
    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        const auto tick=field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick];
        if (tick==sample_tick && !scanned) {
            for (int k=0;k<kCapacity;++k) if (z.w.alive(k)) {
                const int age=z.record[k].age;
                if (age<7 || age>128) continue;
                const auto uid=field<std::uint64_t>(z.w.row,kAgentIdOffset)[k];
                const auto draw=counter_rng32({seed,1u},0x71dfeeu,uid,0,0);
                roster<<uid<<':'<<k<<':'<<age<<':'<<draw<<' ';
            }
        }
        Sample::value(z,j,sites,key,action,bad);
    }
};
}
int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=2 || !(std::cin>>seed)) return 2;
    diagonal::enabled=true; gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto meter=std::make_unique<RosterSample>(argv[1]);
    auto& w=*meter;
    w.seed=seed; w.pool=true; w.mode=1;
    Test test; test.inspect=true;
    long ticks=0,decisions=0,births=0,paid=0;
    ReadingCounts c;
    for (int k=0;k<24;++k) {
        w.q={};
        c=play(*z,env,2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        ticks+=c.ticks; decisions+=c.decisions; births+=c.births; paid+=w.q.paid;
    }
    assert(births==long(z->w.header()[kBirthCount]));
    assert(w.scanned==(ticks>sample_tick));
    assert(w.capture.empty()==(w.eligible==0));
    std::cout<<seed<<','<<ticks<<','<<decisions<<','<<births<<','<<c.active<<','
             <<w.at_sample<<','<<w.eligible<<','<<paid<<'\n';
    std::cout<<w.capture<<'\n'<<w.roster.str()<<'\n';
    keep_state(*z,std::string(argv[1])+".entry");
}
