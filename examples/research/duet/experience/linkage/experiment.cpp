// Compile the ordinary serial adapter directly. No kernel patches after 57,600.
#include "rows.hpp"
#define main previous_recorder_main
#include "../bias/replay.cpp"
#undef main
#include <fstream>

namespace {
using namespace linkage;
template<class T>
void take(std::ifstream& src,T* where,std::size_t n=1) {
    if (n && !src.read(reinterpret_cast<char*>(where),sizeof(T)*n)) std::abort();
}

std::unique_ptr<Arena> restore(unsigned seed,const char* path) {
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    std::ifstream src(path,std::ios::binary);
    take(src,z->w.row,kStateBytes);
    auto* hd=z->w.header();
    assert(hd[kNextAbsoluteTick]==57600 && hd[kRngKey]==seed && !hd[kStatus]);
    int count=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        ++count;
        auto& g=z->genes[j];
        for (auto& s:g.copy) {
            int n;
            take(src,&n);
            assert(n>=0 && n<=6);
            s.reset(n);
            take(src,s.bases.data(),s.bases.size());
        }
        for (auto& p:g.silent) take(src,p,2);
        auto& net=z->net[j];
        net.express(g,false);
        take(src,net.h.data(),net.size());
        auto& h=z->record[j];
        take(src,&h.age);
        assert(h.age>=0 && h.age<=511);
        for (int i=1;i<=std::min(h.age,6);++i) take(src,&h.value[(h.age-i)%128]);
        for (int i=1;i<=std::min(h.age,2);++i) {
            take(src,&h.sites[(h.age-i)%2]);
            take(src,&h.amounts[(h.age-i)%2]);
        }
        // The frame omits the last two fee flags. These appear only in
        // the observer. The first sampled decision is 15 ticks away.
        static_assert((57600+15)%19==7);
        int check[6];
        h.replay(net,limit,check,6);
        assert(std::equal(net.h.begin(),net.h.end(),check));
    }
    assert(count==z->live() && count>0 && src.peek()==EOF);
    return z;
}

void challenge(Arena& z,unsigned seed,unsigned field_key,Law law,std::FILE* out) {
    const Habitat env(field_key,interleaved,2,limit,60);
    Watcher w(law);
    Test test;
    test.inspect=true;
    const auto mutations=z.w.header()[kMutationCount];
    for (int i=1;i<=4;++i) {
        if (!z.live()) break;
        w.q={};
        w.dose={};
        w.check.verified=0;
        const auto c=play(z,env,3600,384,false,test,w);
        assert(w.check.verified==2*c.births && w.q.audited==c.checks &&
               z.w.header()[kMutationCount]==mutations && !c.changes.point_changes &&
               !c.changes.additions && !c.changes.deletions &&
               !c.changes.up_attempts && !c.changes.down_attempts);
        std::cout<<seed<<','<<field_key<<','<<names[law]<<','<<i<<','<<w.check.verified;
        w.dose.emit();
        for (auto x:{w.q.exposure,w.q.paid,w.q.third_paths}) std::cout<<','<<x;
        c.emit();
    }
    boundary(z,out,out);
}
}

#ifndef LINKAGE_NO_MAIN
int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed)) return 2;
    auto source=restore(seed,argv[1]);
    auto* out=std::fopen(argv[2],"wbx");
    if (!out) return 3;
    boundary(*source,out,out);
    for (int i=0;i<5;++i) {
        unsigned key;
        if (!(std::cin>>key) || (i==0)!=(key==seed)) return 4;
        for (auto law:{whole,rare,rows,block,inactive}) {
            if (i && law==inactive) continue;
            auto copy=std::make_unique<Arena>(*source);
            challenge(*copy,seed,key,law,out);
        }
    }
    return (!std::fclose(out) && std::cout.flush()) ? 0 : 5;
}
#endif
