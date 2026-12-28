#pragma once
namespace {
// Every site has two alternating schedules. For a fixed parity, at most
// five consecutive spoilage blocks can intersect any 64-tick window.
// Pack three phase bits and five decisions in each byte. All addressed
// draws are stateless. The extra draws cannot advance another RNG stream.
struct Spoilage {
    __device__ __forceinline__ static unsigned prepare(unsigned seed,int site,
                                                        unsigned first,int risk) {
        unsigned result=0;
        #pragma unroll 1
        for (int p=0;p<2;++p) {
            const unsigned v=first/2+(counter_rng32({seed,1u},0x71d114u,site,p,0)&7u);
            unsigned byte=v&7u;
            #pragma unroll 1
            for (int i=0;i<5;++i) {
                unsigned sample=counter_rng32({seed,1u},0x71d115u,site,v/8+i,p);
                byte|=unsigned(int(sample&1023u)<risk)<<(3+i);
            }
            result|=byte<<(8*p);
        }
        return result;
    }
    __device__ __forceinline__ static bool spoiled(unsigned record,unsigned first,unsigned tick) {
        const unsigned byte=record>>(8*(tick&1));
        const unsigned block=((byte&7u)+tick/2-first/2)/8;
        return (byte>>(3+block))&1u;
    }
};
}
