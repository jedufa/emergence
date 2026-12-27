// Follow two factual recoveries. Future fields never affect the next factual fork.
#include "exception.cpp"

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
    unsigned field;
    std::vector<unsigned> keys;
    while (std::cin>>field) keys.push_back(field);
    const std::string root=std::string(argv[3])+"/";
    for (unsigned original:{4200141096u,3940316921u}) {
        auto life=std::make_unique<Arena>(*z);
        auto factual=std::make_unique<LongWatch>(source);
        const Habitat past(original,interleaved,2,limit,60);
        point_mask=original==4200141096u ? 0u : 853u;
        int previous=57600;
        for (int tick:{58500,59400,61200,64800,68400}) {
            Test actual;
            actual.inspect=true;
            const auto leg=play(*life,past,tick-previous,384,true,actual,*factual);
            assert(leg.ticks==tick-previous && life->live() && life->w.header()[kNextAbsoluteTick]==unsigned(tick));
            previous=tick;
            const auto prefix=std::to_string(original)+"."+std::to_string(tick);
            snapshot(*life,root+prefix);
            for (auto k:keys) {
                unsigned next=k ? k : original;
                const Habitat future(next,interleaved,2,limit,60);
                for (int a=0;a<(k ? 3 : 1);++a) {
                    auto copy=std::make_unique<Arena>(*life);
                    auto b=std::make_unique<LongWatch>(*factual);
                    Test t;
                    t.inspect=a!=2;
                    if (a==2) {t.replace=3;t.from=2;}
                    const auto stats=play(*copy,future,72000-tick,384,a==0,t,*b);
                    assert(copy->w.header()[kNextAbsoluteTick]==tick+stats.ticks);
                    std::cout<<original<<','<<tick<<','<<life->live()<<','<<next<<','<<a;
                    stats.emit();
                    if (copy->live()) snapshot(*copy,root+prefix+"."+std::to_string(next)+"."+std::to_string(a));
                }
                std::cout.flush();
            }
        }
    }
    return std::cout ? 0 : 1;
}
