#pragma once
#include "../growth/field.hpp"

namespace {
namespace headroom {
using namespace growth;
enum class Growth { blank, link_only, move };

// Last unit carrying any contrast between actions. This can be
// behaviorally silent. No controller state or observation enters here.
inline int candidate(const Strand& strand, int previous) {
    for (int i=previous-1; i>=0; --i) {
        for (int k=1; k<kActions; ++k)
            if (strand.read(motor(i,k))!=strand.read(motor(i,0))) return i;
    }
    return -1;
}

inline bool connect(Strand& strand, int old, Growth mode) {
    assert(strand.size==old+1);
    for (int k=length(old); k<length(old+1); ++k) assert(!strand.read(k));
    if (mode==Growth::blank) return false;
    const int origin=candidate(strand,old);
    if (origin<0) return false;
    strand.bases[link(old,origin)]=1;
    if (mode==Growth::move)
        for (int k=0; k<kActions; ++k)
            std::swap(strand.bases[motor(old,k)],strand.bases[motor(origin,k)]);
    return true;
}

// Rejection of the short tail gives equal probability to each address.
// The proposal, address and direction have separate counter lanes.
inline int address(uint2 key,std::uint64_t child,int side,int n) {
    assert(n>=1 && n<=length(12));
    const auto size=unsigned(n);
    for (unsigned attempt=0;;++attempt) {
        const auto x=counter_rng32(key,0x71d441u,child,side,attempt);
        const auto m=std::uint64_t(x)*size;
        if (unsigned(m)>=(-size)%size) return int(m>>32);
    }
}

struct Budget {
    Growth mode;
    long proposals{},applied{},changed{},extended{},linked{},moved{};

    void point(Strand& strand,uint2 key,std::uint64_t child,int side) {
        const auto v=counter_rng4x32(key,0x71d440u,child,side,0);
        if ((v.x&1023u)>=288u) return;
        ++proposals;
        if (!strand.size) return;
        ++applied;
        auto& locus=strand.bases[address(key,child,side,length(strand.size))];
        const int next=clamp_int(int(locus)+((v.y&1u) ? 1 : -1),-3,3);
        changed+=next!=locus;
        locus=Allele(next);
    }

    // The usual engine transmitted these two strands and applied the
    // resize draws with its per-locus mutations disabled. Recreate each
    // transmission from its actual parent, edit once, then resize to
    // the same recorded size. Leave the silent pairs alone.
    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        assert(!w.rule.point && !w.rule.by_rank && !w.rule.duplicate);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& child=w.genes[slot];
        for (int side:{0,1}) {
            const auto parent=side ? e.parent_b_id : e.parent_a_id;
            const auto p=w.by_id.at(parent);
            assert(p!=slot && w.w.ids()[p]==parent);
            const auto& original=w.genes[p].copy[(bits>>side)&1u];
            auto& strand=child.copy[side];
            const int old=original.size, width=strand.size;
            const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,side,0);
            assert(width==move_size(old,w.rule,draw.x));
            assert(std::equal(strand.bases.begin(),strand.bases.begin()+length(std::min(old,width)),
                              original.bases.begin()));
            strand=original;
            point(strand,key,e.agent_id,side);
            if (width!=old) strand.edit(width);
            if (width>old) {
                ++extended;
                if (connect(strand,old,mode)) {
                    ++linked;
                    moved+=mode==Growth::move;
                }
            }
        }
        w.net[slot].express(child,false);
    }

    void after(Arena&,std::uint64_t) {}
};
} // headroom
}
