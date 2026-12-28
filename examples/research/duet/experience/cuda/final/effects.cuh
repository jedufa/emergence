#pragma once
#include "frame.cuh"
namespace {
// A stationary attacker always addresses its east neighbor. The bit
// describes a destination, so it also catches a mover entering that cell.
// No target health read is needed until movement and payment complete.
__device__ __forceinline__ std::uint64_t effects(
    std::uint8_t* row, Frame& frame, Board& board, std::uint16_t* occ, const unsigned* attacks,
    unsigned& ticket, int j, int a, int intake, unsigned tick
) {
    const int i=frame.pos[j];
    auto& energy=frame.energy[j];
    const int age=frame.age(j)+1;
    Cell cell=board.get(i);
    const int attacked=(attacks[i>>5]>>(i&31))&1u;
    int hp=frame.health(j)-3*attacked;
    int balance=int(energy)-(a!=0)+intake;
    if (a>=1 && a<=4)
        balance-=1+field<std::uint8_t>(row,kTerrainOffset)[i]+frame.move(j);
    cell.visit(abs(intake));
    board.put(i,cell);
    if (cell.active())
        hp-=max(1,cell.active()-frame.resist(j));
    hp-=cell.jungle()>24+frame.tolerance(j);
    const int lifespan=frame.span(j);
    // At most 511 ticks old on arrival. All live agents have positive
    // health at attack time. Health can therefore never underflow int16.
    frame.update(j,age,hp);
    energy=clamp_i16(balance);
    std::uint64_t delta=std::uint64_t(intake!=0)<<kEedDeltaShift;
    if (balance<=0 || hp<=0 || age>lifespan) {
        clear_alive(field<std::uint32_t>(row,kAliveWordsOffset),j);
        occ[i]=kEmpty;
        delta|=1ull<<kDeathDeltaShift;
    } else if (balance>=60 && (a==0 || (a==5 && tick<2400))) {
        const unsigned sex=frame.sex(j);
        ticket=frame.uid(j)|(sex<<31);
    }
    return delta;
}

// Each eligible agent advertises its UID and sex once. A zero ticket
// includes empty, dead and ineligible candidates. All UIDs fit in 25 bits.
__device__ __forceinline__ std::uint16_t mate(int j,const std::uint16_t* pos,
                                              const std::uint16_t* occ,const unsigned* tickets) {
#ifdef FINAL_REUSE
    // Bit 30 keeps even an ineligible ticket above all valid nursery bids.
    constexpr unsigned mask=~(1u<<30);
#else
    constexpr unsigned mask=~0u;
#endif
    const unsigned self=tickets[j]&mask;
    if (!self) return kEmpty;
    unsigned least=0xffffffffu;
    std::uint16_t choice=kEmpty;
    #pragma unroll
    for (int d=1;d<=4;++d) {
        const auto m=occ[movement_target(pos[j],d)];
        const unsigned v=m==kEmpty ? 0u : (tickets[m]&mask);
        // All compatible candidates share the same top bit.
        if (v && ((v^self)>>31) && v<least) { least=v; choice=m; }
    }
    return choice;
}
__device__ __forceinline__ std::uint16_t nursery(int a,int b,const std::uint16_t* pos,
                                                 const std::uint16_t* occ) {
    unsigned least=kEmpty;
    #pragma unroll
    for (int k=0;k<2;++k) {
        const auto site=pos[k ? b : a];
        #pragma unroll
        for (int d=1;d<=4;++d) {
            const unsigned v=movement_target(site,d);
            if (occ[v]==kEmpty) least=min(least,v);
        }
    }
    return std::uint16_t(least);
}
} // namespace
