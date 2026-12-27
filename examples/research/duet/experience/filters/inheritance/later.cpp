// Branch after all events of the step containing the later focal birth.
#include "exception.cpp"

namespace {
struct Focal : Recovery {
    using Recovery::Recovery;
    bool seen{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        LongWatch::birth(z,j,e,key);
        if (e.agent_id!=171944) return;
        const auto choice=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=z.genes[j];
        const auto& base=z.genes[z.by_id.at(e.parent_b_id)].copy[(choice>>1)&1u];
        assert(!seen && e.absolute_tick==58288 && !z.record[j].age);
        assert(base.bases.at(45)==0 && g.copy[1].bases.at(45)==1 && growth::link(3,0)==45);
        std::cerr<<e.agent_id<<' '<<e.absolute_tick<<' '<<e.parent_a_id<<' '<<e.parent_b_id
                 <<' '<<(choice&1u)<<' '<<((choice>>1)&1u)<<" 1 45 0 1";
        for (auto& s:g.copy) {
            std::cerr<<' '<<s.size;
            for (int v:s.bases) std::cerr<<' '<<v;
        }
        std::cerr<<'\n';
        seen=true;
    }
};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    constexpr unsigned seed=4082144908u;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int i=1;i<=24;++i) window(seed,"pool128",*z,source,env,"source",i,nullptr);
    source.pool=false;
    snapshot(*z,argv[2]);
    point_mask=853;
    Focal w(source);
    Test test;
    test.inspect=true;
    const auto init=play(*z,Habitat(3940316921u,interleaved,2,limit,60),689,384,true,test,w);
    int slot=z->by_id.at(171944);
    assert(w.seen && z->w.header()[kNextAbsoluteTick]==58289 && !z->record[slot].age &&
           z->w.ids()[slot]==171944 && z->w.alive(slot));
    std::cout<<"prefix";
    init.emit();
    snapshot(*z,std::string(argv[3])+"/birth");
    unsigned k;
    while (std::cin>>k) {
        const Habitat field(k,interleaved,2,limit,60);
        for (int a=0;a<5;++a) {
            auto copy=std::make_unique<Arena>(*z);
            auto b=std::make_unique<Recovery>(w);
            if (a==1 || a==3) {
                copy->genes[slot].copy[1].bases.at(45)=0;
                copy->net[slot].express(copy->genes[slot],false);
            }
            Test t;
            t.inspect=a!=4;
            if (a==4) {t.replace=3;t.from=2;}
            const auto stats=play(*copy,field,72000-58289,384,a<2,t,*b);
            assert(copy->w.header()[kNextAbsoluteTick]==58289+stats.ticks);
            std::cout<<k<<','<<a;
            stats.emit();
            if (copy->live() || k==3940316921u) snapshot(*copy,std::string(argv[3])+"/"+std::to_string(k)+"."+std::to_string(a));
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 1;
}
