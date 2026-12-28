// Differential testing of the compressed decision cache, fallback path
// and per-site spoilage windows. No simulation or GPU runtime.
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
#define __dp4a signed_dot
#define FINAL_PIN
#include "frame.cuh"
#include "hot.cuh"
#include "board.cuh"
#include "policy.cuh"

int main() {
    alignas(64) static std::uint8_t row[row_bytes]{};
    auto* w=field<std::int32_t>(row,kExpressedPolicyOffset);
    std::mt19937 rng(39218941);
    Policy p;
    int hits=0,misses=0;
    for (int t=0;t<32768;++t) {
        const int j=t%512,r=j/256;
        const int overflow=(t/512)%2 ? rng()%112 : -1;
        for (int i=0;i<28;++i) {
            unsigned word=0;
            for (int b=0;b<4;++b) {
                int v=int(rng()%16)-8;
                if (4*i+b==overflow) v=(rng()&1) ? 8+int(rng()%120) : -9-int(rng()%120);
                word|=(unsigned(v)&255u)<<(8*b);
            }
            w[i*512+j]=int(word);
        }
        p.load(row,j,r);
        if (p.exact[r]!=(overflow<0)) throw std::runtime_error("wide fallback");
        (p.exact[r] ? hits : misses)++;
        for (int i=0;i<28;++i) {
            const auto got=p.exact[r] ? p.weight<true>(row,j,i/4,i%4,r)
                                      : p.weight<false>(row,j,i/4,i%4,r);
            if (got!=w[i*512+j]) throw std::runtime_error("policy");
        }
    }
    int checks=0;
    for (int i=0;i<32768;++i) {
        const unsigned seed=rng(),site=rng()%1024;
        const unsigned first=i<16 ? i : i<32 ? 71936-(i-16) : rng()%71937;
        const int risk=(i&1) ? 144 : 384;
        const auto record=Spoilage::prepare(seed,site,first,risk);
        for (int k=0;k<64;++k) {
            if (Spoilage::spoiled(record,first,first+k)!=duet::spoiled(seed,site,first+k,risk))
                throw std::runtime_error("spoilage window");
            ++checks;
        }
    }
    std::cout<<hits<<" compact and "<<misses<<" wide policies, "<<checks<<" spoilage draws matched.\n";
}
