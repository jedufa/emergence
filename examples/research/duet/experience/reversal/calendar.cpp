// Verify the realized transitions on all 1,024 sites, independently of
// survival, movement and the choice to gather. Fast path by circular masks.
#include "weather.hpp"
#include <bit>

namespace {
constexpr int per=5;
using Bits=std::uint32_t;
struct Calendar {
    Bits block[2][32]{};
    Calendar() {
        for (Bits i=0;i<32;++i) {
            Bits a=0,b=0;
            for (Bits t=0;t<32;++t) {
                if ((i+t)%32<per) a|=Bits{1}<<t;
                if ((i+t)*per%32<per) b|=Bits{1}<<t;
            }
            assert(std::popcount(a)==per && std::popcount(b)==per);
            assert(std::popcount(a & std::rotr(a,1))==per-1);
            assert(!(b & std::rotr(b,1)));
            block[0][i]=a;
            block[1][i]=b;
        }
    }

    void count(unsigned seed,int stage,int start,int length) const {
        assert(start%32==0 && length%32==0);
        std::uint64_t total[2][4]{};
        for (int site=0;site<kSites;++site) {
            int prior[2]{-1,-1};
            for (int offset=0;offset<length;offset+=32) {
                const auto t=start+offset;
                const auto index=counter_rng32({seed,1u},0x71cf51u,site,t/32,0)%32;
                for (int c:{0,1}) {
                    const Bits x=block[c][index];
                    const int first=x&1, last=x>>31;
                    auto* v=total[c];
                    if (site==0 || !offset) {
                        // Cross-check the lookup against the full runtime call.
                        const Season env{seed,c==0};
                        for (int s=0;s<32;++s) assert(((x>>s)&1)==env.bad(site,t+s,per));
                    }
                    const int bb=std::popcount(x & (x>>1));
                    const int gb=per-first-bb,bg=per-last-bb;
                    v[0]+=31-bb-gb-bg;
                    v[1]+=gb;
                    v[2]+=bg;
                    v[3]+=bb;
                    if (prior[c]>=0) ++v[2*prior[c]+first];
                    prior[c]=last;
                }
            }
        }
        for (int c:{0,1}) {
            auto* v=total[c];
            assert(v[0]+v[1]+v[2]+v[3]==std::uint64_t(length-1)*kSites);
            std::cout << seed << ',' << stage << ',' << (c ? 'B' : 'A') << ','
                      << start << ',' << length << ',' << kSites*length*per/32;
            for (int i=0;i<4;++i) std::cout << ',' << v[i];
            std::cout << '\n';
        }
    }
};
}
int main() {
    Calendar cal;
    unsigned src,host;
    std::cout << "seed,phase,climate,offset,length,spoiled,gg,gb,bg,bb\n";
    while (std::cin>>src>>host) {
        for (int i=0;i<3;++i) cal.count(src,i+1,i*24000,24000);
        cal.count(host,0,0,2400);
    }
    return std::cin.eof() && std::cout.flush() ? 0 : 1;
}
