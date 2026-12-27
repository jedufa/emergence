// Host differential test. No CUDA runtime or patched W32 kernel is required.
// g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_UNITS=2 genes_test.cpp
#include <bitset>
#define ROW_REFERENCE
#include "../linkage/rows.hpp"
#undef ROW_REFERENCE

namespace {
#include "genes.hpp"

namespace control {
using namespace growth;
// Exercise the original observer, omitting only the unrelated file and
// full-world action bookkeeping of the opening study.
struct Watch : Nothing {
    void value(const Arena&,int,const std::uint8_t*,uint2,int,bool) {}
};
#include "../duplication/spare.hpp"

void make_parent(Arena& z,Spare& w,mem::Genes& parent,int j,int sizes,std::mt19937& rng) {
    parent.reset();
    for (int a:{0,1}) {
        auto& ref=z.genes[j].copy[a];
        auto& s=parent.copy[a];
        ref.reset(sizes%7);
        sizes/=7;
        s.size=ref.size;
        auto& tags=w.family[j].side[a];
        tags.reset();
        for (int k=0;k<length(ref.size);++k) {
            ref.bases[k]=s.bases[k]=int(rng()%7)-3;
            tags[k]=s.bases[k] && (rng()&1u);
            s.mark(k,tags[k]);
        }
        for (int i=0;i<states;++i) z.genes[j].silent[i][a]=parent.silent[i][a]=rng()%7;
    }
}

void check_genes(const Pair& ref,const Descent& tags,const mem::Genes& child) {
    assert(ref.size()==child.size());
    for (int a:{0,1}) {
        const auto& s=child.copy[a];
        assert(ref.copy[a].size==s.size && s.marks()==tags.side[a].count());
        for (int k=0;k<length(6);++k) {
            assert(ref.copy[a].read(k)==s.bases[k]); // includes unused storage
            assert(s.marked(k)==tags.side[a][k] && (!s.marked(k) || s.bases[k]));
        }
        for (int i=0;i<states;++i) assert(ref.silent[i][a]==child.silent[i][a]);
    }
    unsigned removed[4]{};
    for (int mode=0;mode<4;++mode) {
        auto copy=child;
        removed[mode]=copy.remove(mode);
        assert(copy.marks()+removed[mode]==child.marks() && !copy.remove(mode));
        for (int a:{0,1}) for (int k=0;k<length(ref.copy[a].size);++k) {
            const bool third=k>=length(2) && k<length(3);
            const bool erase=tags.side[a][k] && (mode==1 || mode==(third ? 2 : 3));
            assert(copy.copy[a].read(k)==(erase ? 0 : ref.copy[a].read(k)));
            assert(copy.copy[a].marked(k)==(tags.side[a][k] && !erase));
        }
    }
    assert(!removed[0] && removed[1]==child.marks() && removed[1]==removed[2]+removed[3]);
}

void check_net(Circuit& ref,mem::Net& net,int twin) {
    assert(net.size()==ref.size() && net.depth()==ref.depth());
    for (int v:net.h) assert(!v);
    for (int x:{1,-3,1023,32767,0,-32768,-1,8,2,0}) {
        int prior[6],next[6],actual[kActions],expected[kActions];
        std::copy_n(net.h,6,prior);
        net.apply(prior,next,x);
        net.step(x);
        ref.step(x,limit);
        assert(std::equal(ref.h.begin(),ref.h.end(),net.h));
        assert(std::equal(ref.h.begin(),ref.h.end(),next));
        if (twin>=0) assert(net.h[twin]==ref.h.back());
        ref.scores(ref.h.data(),96,expected);
        net.scores(net.h,96,actual);
        assert(std::equal(expected,expected+kActions,actual));
    }
}

// Use the named-address CPU reference for both bases and indicator loci.
// Equal alleles need not have the same provenance.
void packet(Arena& z,Spare& w,int j,const LifecycleEventRow& e,uint2 key,
            linkage::Law law,const mem::GeneticCounts& q) {
    const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
    linkage::Dose d;
    const auto plain=z.net[j];
    for (int a:{0,1}) {
        const int c=(bits>>a)&1u;
        auto& s=z.genes[j].copy[a];
        auto& other=z.genes[a].copy[1-c];
        linkage::send(s,other,law,key,e.agent_id,a,d);
        auto u=s,v=other;
        for (int k=0;k<length(u.size);++k) u.bases[k]=w.family[a].side[c][k];
        for (int k=0;k<length(v.size);++k) v.bases[k]=w.family[a].side[1-c][k];
        linkage::Dose ignored;
        linkage::send(u,v,law,key,e.agent_id,a,ignored);
        for (int k=0;k<length(u.size);++k) w.family[j].side[a][k]=u.bases[k];
    }
    assert(d.joint==q.joint && d.eligible==q.packet_eligible && d.switched==q.switched);
    assert(d.changed==q.changed && d.loci==q.loci && d.copies==q.copies && d.mosaics==q.mosaics);
    z.net[j].express(z.genes[j],false);
    if (law==linkage::inactive || law==linkage::whole) assert(linkage::same(plain,z.net[j]));
}

void run() {
    auto z=std::make_unique<Arena>(19,Rule{0,6,24,24,8,false,false,0},60,64);
    z->reset();
    Spare w{};
    std::mt19937 rng(17011);
    mem::Genes pa,pb,child;
    mem::Net net;
    // Poison a reused destination to catch incomplete initialization.
    std::memset(&child,0xa5,sizeof(child));
    std::memset(&net,0xa5,sizeof(net));
    constexpr int j=2;
    LifecycleEventRow e{};
    e.parent_a_id=z->w.ids()[0];
    e.parent_b_id=z->w.ids()[1];
    mem::GeneticCounts totals{};
    long cases=0,twins=0;
    for (int a=0;a<49;++a) for (int b=0;b<49;++b) {
        make_parent(*z,w,pa,0,a,rng);
        make_parent(*z,w,pb,1,b,rng);
        for (int t=0;t<29;++t) {
            const uint2 key{unsigned(rng()),unsigned(rng())};
            const bool mutate=t<24;
            const auto law=mutate ? linkage::whole : linkage::Law(t-24);
            w.frozen=!mutate;
            w.mode=t%3;
            // Allocate an artificial newborn UID, using a distinct live
            // destination slot so real CPU arrival assertions stay active.
            e.agent_id=z->by_id.size();
            z->by_id.push_back(j);
            z->w.ids()[j]=e.agent_id;
            z->w.header()[kNextAbsoluteTick]=++cases;
            z->arrive(j,e,key,mutate);
            w.birth(*z,j,e,key);
            mem::GeneticCounts q{};
            mem::inherit(child,net,pa,pb,key,e.agent_id,mutate,w.mode,law,q);
            if (!mutate) packet(*z,w,j,e,key,law,q);
            check_genes(z->genes[j],w.family[j],child);
            check_net(z->net[j],net,w.family[j].twin);
            twins+=w.family[j].twin>=0;
#define MATCH(counter,ref) totals.counter+=q.counter; assert(totals.counter==(ref).counter)
            MATCH(point_changes,z->tally);
            MATCH(up_attempts,z->tally);
            MATCH(down_attempts,z->tally);
            MATCH(additions,z->tally);
            MATCH(deletions,z->tally);
            MATCH(eligible,w);
            MATCH(populated,w);
            MATCH(placed,w);
            MATCH(inherited,w);
            MATCH(lost,w);
#undef MATCH
        }
    }
    assert(w.donated==w.inherited+w.lost && w.lost>0 && w.placed>0 && twins>0);
    std::cout<<cases<<" differential births passed, "<<twins<<" twins, "
             <<w.placed<<" placed, "<<w.lost<<" lost\n";
}
} // namespace control
} // namespace

int main() { control::run(); }
