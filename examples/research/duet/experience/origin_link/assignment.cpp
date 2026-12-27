#include "assignment.hpp"
#include "../opening/long.cpp"

namespace {
struct Choices : LongWatch {
    explicit Choices(const LongWatch& w):LongWatch(w) {}
    void charge(Arena& z,uint2 key,int* scores) {
        LongWatch::charge(z,key,scores);
        auto& p=allocation::study;
        for (int j=0;j<kCapacity;++j) {
            auto& m=p.r[j];
            m.check=false;
            if (!z.w.alive(j)) continue;
            const auto& g=z.genes[j];
            if (g.size()<3 || g.get(input(1)) || g.get(input(2))) continue;
            const int x=g.edge(1,0,false),y=g.edge(2,1,false);
            const int q=x*y*sgn(g.get(input(0)));
            if (!q || g.edge(2,0,false)!=-x*y ||
                q*(g.get(motor(2,0))-g.get(motor(2,5)))<=0) continue;
            m.check=true;
            const auto& net=z.net[j];
            m.observed=q*sgn(net.h[2]);
            for (int a=0;a<kActions;++a) m.votes[a]=q*z.env.gain*net.units[2].out[a];
            const auto& h=z.record[j];
            const int b=h.age>=2 ? std::min(h.back(2),limit) : 0;
            const int c=h.age>=3 ? std::min(h.back(3),limit) : 0;
            assert(m.observed==sgn(c-b));
        }
    }
    void after(Arena& z,std::uint64_t tick) {
        LongWatch::after(z,tick);
        const auto& p=allocation::study;
        for (int j=0;j<kCapacity;++j) if (p.r[j].check)
            assert(p.r[j].intake==gate::amount[j]);
    }
};

void branch(unsigned seed,unsigned field_seed,bool shuffled,const Arena& source,
            const LongWatch& original,std::FILE* out) {
    auto z=std::make_unique<Arena>(source);
    Choices w(original);
    const Habitat env(field_seed,interleaved,2,limit,60);
    auto& p=allocation::study;
    p={};
    p.active=true;
    p.shuffle=shuffled;
    for (int i=1;i<=4;++i) {
        std::cout<<field_seed<<','<<int(shuffled)<<',';
        window(seed,"pool128",*z,w,env,"hard",i,nullptr);
    }
    p.save(out,seed,field_seed);
    std::cout.flush();
}
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed)) return 2;
    std::FILE* out=std::fopen(argv[2],"ab");
    assert(out);
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    LongWatch w(argv[1],nullptr);
    w.pool=true;
    for (int i=1;i<=24;++i) {
        std::cout<<seed<<",-1,";
        window(seed,"pool128",*z,w,env,"source",i,nullptr);
    }
    w.pool=false;
    for (int i=-1;i<6;++i) {
        const auto field_seed=i<0 ? seed : 4260000011u+11789u*unsigned(i);
        branch(seed,field_seed,false,*z,w,out);
        branch(seed,field_seed,true,*z,w,out);
    }
    return std::fclose(out) || !std::cout.flush();
}
