// Standalone history and controller differential check. No world transitions.
// c++ -std=c++20 -O2 hot_test.cpp -o /tmp/duet-hot-test && /tmp/duet-hot-test
#include "../protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET
#include <cstddef>
namespace {
unsigned __funnelshift_r(unsigned lo,unsigned hi,int bits) {
    return unsigned(((std::uint64_t(hi)<<32)|lo)>>(bits&31));
}
}
#define __device__
#define __forceinline__ inline
#include "hot.cuh"
#include "frame.cuh"
#include "cache.cuh"

int main() {
    static duet::Overlay current{},reference{};
    alignas(64) static std::uint8_t row[row_bytes]{};
    static duet_hot::Scratch hot;
    static Working working;
    std::mt19937 rng(34987);
    auto check=[](bool p,const char* what){ if (!p) throw std::runtime_error(what); };
    int cases=0,steps=0;
    for (int j=0;j<512;++j) {
        const int site=(5*j+1)%kSites;
        field<std::uint16_t>(row,kPositionOffset)[j]=site;
        auto& age=field<std::uint16_t>(row,kAgeOffset)[j];
        auto& word=field<std::uint32_t>(row,kAliveWordsOffset)[j/32];
        auto& a=current.agent[j];
        auto& b=reference.agent[j];
        auto reset=[&](int width,int n) {
            age=n;
            b={};
            b.age=age;
            b.genes.reset(width);
            for (auto& s:b.genes.copy) for (auto& v:s.bases) v=int(rng()%7)-3;
            b.net.express(b.genes);
            for (auto& v:b.values) v=std::int16_t(rng());
            for (auto& v:b.sites) v=rng()%1024;
            for (auto& v:b.amounts) v=int(rng()%15)-7;
            a=b;
            word|=1u<<(j&31);
        };
        for (int rep=0;rep<21;++rep) {
            reset(rep%7,rng()%203);
            const int k=1+int(rng()%64);
            const unsigned start=age+(rng()%57200);
            current.item.seed=reference.item.seed=rng();
            current.item.field=reference.item.field=rng();
            std::memset(&hot,rep+3,sizeof hot);
            hot.load(current,j,start);
            for (int i=0;i<k;++i) {
                const unsigned tick=start+i;
                int g[6];
                b.replay(g,true);
                working.load(a.net,j);
                const auto h=hot.replay(a,j,age,tick,working.get(j));
                for (int l=0;l<a.net.size();++l) check(h[l]==g[l],"replay");
                int scores[7];
                b.net.scores(g,1,scores);
                const auto p=hot.motors(j,h,b.net.size());
                for (int m=0;m<7;++m)
                    check(int(((m<4?p.x:p.y)>>(8*(m&3)))&255u)-64==scores[m],"motor");
                const int action=(rng()&1) ? 5 : 2;
                field<std::uint16_t>(row,kResourceOffset)[site]=rng()%10;
                field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)]=
                    std::int16_t(rng());
                const int stock=field<std::uint16_t>(row,kResourceOffset)[site];
                const int amount=hot.observe(current,j,action,tick,j&1,stock,site,
                    4+(abs(int(field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)]))&3));
                field<std::uint16_t>(row,kResourceOffset)[site]=stock;
                duet::observe(reference,row,j,action,tick,j&1);
                check(amount==b.amounts[b.age%2],"intake");
                ++steps;
                ++age;
                if ((rep%3==1 && i==k-1) || (rng()%43==0)) {
                    word&=~(1u<<(j&31));
                    hot.died(j,tick);
                    break;
                } else if (rng()%27==0 || (rep%3==2 && i==k-1)) {
                    reset(rng()%7,0);
                    hot.born(a.net,j);
                } else {
                    const int energy=std::int16_t(rng());
                    b.values[b.age++%6]=energy;
                    hot.record(j,tick,energy);
                }
            }
            hot.flush(current,row,j,start+k-1);
            check(!std::memcmp(&a,&b,sizeof a),"flush");
            ++cases;
        }
    }
    std::cout<<cases<<" launch histories, "<<steps<<" decisions matched.\n";
}
