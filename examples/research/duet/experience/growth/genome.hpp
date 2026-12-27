// An opt-in variable-length controller for the serial W32 experiments.
#pragma once
#include "../memory/cell.hpp"
#include <algorithm>
#include <limits>

namespace {
namespace growth {
using namespace experience;
using Values=std::vector<int>;
using Allele=std::int8_t;
constexpr int states=2;   // independent silent pairs for the size counter
constexpr int limit=1023;
inline int sgn(int v) { return (v>0)-(v<0); }

// L(n) = n inputs + n ranks + 7n motor coefficients + n*n links.
// Row i owns its incident links to every earlier index in both directions
// and one diagonal element. Adding a row preserves every earlier address.
constexpr int length(int size) { return size*(size+9); }
constexpr int input(int i) { return length(i); }
constexpr int rank(int i) { return length(i)+1; }
constexpr int motor(int i,int k) { return length(i)+2+k; }
constexpr int link(int i,int j) { // from j into i
    return i>=j ? length(i)+9+2*j : length(j)+10+2*i;
}

// Assign the first 22 draws in exactly the published two-unit order.
// Later units use the prefix layout directly. A one-unit chromosome
// has ten physical loci. A draw at an absent address cannot mutate it.
constexpr int legacy(int k) {
    if (k<2) return input(k);
    if (k<4) return rank(k-2);
    if (k<8) return link((k-4)/2,(k-4)%2);
    if (k<22) return motor(k%2,(k-8)/2);
    return k;
}
static_assert(length(1)==10 && length(2)==22 && length(3)==36);

struct Rule {
    int initial{1}, ceiling{6}, grow{4}, shrink{4}, point{8};
    bool by_rank{}, duplicate{};
    int floor{1};  // zero permits an empty chromosome, opt-in only
    void check() const {
        // The numerical guard is independent of the experiment's ceiling.
        assert((floor==0 || floor==1) && initial>=floor && initial<=ceiling && ceiling<=128);
        assert(point>=0 && point<=1024 && grow>=0 && shrink>=0 && grow+shrink<=1024);
    }
};

inline int move_size(int n,const Rule& rule,unsigned draw) {
    const int value=draw&1023u;
    if (value<rule.grow) return std::min(n+1,rule.ceiling);
    if (value<rule.grow+rule.shrink) return std::max(n-1,rule.floor);
    return n;
}

struct Strand {
    int size=1;
    std::vector<Allele> bases=std::vector<Allele>(length(1));
    int read(int k) const { return k<int(bases.size()) ? bases[k] : 0; }
    void reset(int n) { size=n; bases.assign(length(n),0); }
    void edit(int next,int from=-1) {
        const int i=size;
        assert(next>=0 && next<=128 && std::abs(next-i)<=1);
        bases.resize(length(next),0);
        if (next>size && from>=0) {
            assert(from<i);
            std::copy_n(bases.begin()+length(from),9,bases.begin()+length(i));
            for (int j=0;j<i;++j) {
                bases[link(i,j)]=bases[link(from,j)];
                bases[link(j,i)]=bases[link(j,from)];
            }
            bases[link(i,i)]=bases[link(from,from)];
        }
        size=next;
    }
    int mutate(uint2 key,std::uint64_t child,int parent,int rate) {
        int changes=0;
        if (!rate || !size) return changes;
        const int stop=std::max(22,length(size));
        for (int k=0;k<stop;k+=4) {
            const auto v=counter_rng4x32(key,0x71cf03u,child,parent,k/4);
            const unsigned r[]={v.x,v.y,v.z,v.w};
            for (int h=0;h<4 && k+h<stop;++h) {
                if (int(r[h]&1023u)>=rate) continue;
                const int site=legacy(k+h);
                if (site>=int(bases.size())) continue;
                auto& b=bases[site];
                auto value=clamp_int(int(b)+(r[h]&1024u ? 1 : -1),-3,3);
                changes+=value!=b;
                b=Allele(value);
            }
        }
        return changes;
    }
};

struct Pair {
    Strand copy[2];
    int silent[states][2]={{1,1},{1,1}};
    void reset(int n) {
        for (auto& s:copy) s.reset(n);
        for (auto& q:silent) q[0]=q[1]=n;
    }
    int size() const { return std::max(copy[0].size,copy[1].size); }
    int get(int k) const { return copy[0].read(k)+copy[1].read(k); }
    int edge(int i,int j,bool by_rank) const {
        if (!(by_rank ? get(rank(i))>get(rank(j)) : i>j)) return 0;
        return sgn(get(link(i,j)));
    }
};

struct Unit {
    int sense{},begin{},end{};
    std::array<int,kActions> out{};
};
struct Edge { int from,weight; };
struct Circuit {
    std::vector<Unit> units;
    std::vector<Edge> edges;
    Values h;
    void express(const Pair& g,bool by_rank) {
        units.resize(g.size());
        edges.clear();
        h.assign(g.size(),0);
        for (int i=0;i<g.size();++i) {
            auto& u=units[i];
            u.sense=sgn(g.get(input(i)));
            u.begin=int(edges.size());
            for (int j=0;j<g.size();++j) {
                const int v=g.edge(i,j,by_rank);
                if (v) edges.push_back({j,v});
            }
            u.end=int(edges.size());
            for (int k=0;k<kActions;++k) u.out[k]=g.get(motor(i,k));
        }
    }
    int size() const { return int(units.size()); }
    void apply(const int* before,int* after,int x,int bound=limit) const {
        for (int i=0;i<size();++i) {
            const auto& u=units[i];
            int value=u.sense*x;
            for (int j=u.begin;j<u.end;++j) value+=before[edges[j].from]*edges[j].weight;
            after[i]=clamp_int(value,-bound,bound);
        }
    }
    void step(int x,int bound) {
        if (units.empty()) return;
        int tmp[128];
        apply(h.data(),tmp,x,bound);
        std::copy_n(tmp,size(),h.data());
    }
    void scores(const int* values,int gain,int* out) const {
        std::fill_n(out,kActions,0);
        for (int i=0;i<size();++i) {
            const int v=sgn(values[i])*gain;
            for (int k=0;k<kActions;++k) out[k]+=units[i].out[k]*v;
        }
    }
    // Longest path from a nonzero sensory weight to a motor contrast.
    // A structural upper bound. Cancellation and clipping can hide a path.
    int depth() const {
        Values v(size()),tmp(size());
        for (int i=0;i<size();++i) v[i]=units[i].sense!=0;
        int deepest=0;
        for (int t=1;t<=size();++t) {
            for (int i=0;i<size();++i) {
                const auto& u=units[i];
                if (v[i]) for (int k=1;k<kActions;++k)
                    if (u.out[k]!=u.out[0]) deepest=t;
                tmp[i]=0;
                for (int k=u.begin;k<u.end;++k) tmp[i]|=v[edges[k].from];
            }
            v.swap(tmp);
        }
        for (auto q:v) assert(q==0);
        return deepest;
    }
};

struct Tally {
    long additions{},deletions{},point_changes{};
    long up_attempts{},down_attempts{};
    int largest{};
};

struct WorldState : State {
    Pair genes[kCapacity];
    Circuit net[kCapacity];
    Rule rule;
    Tally tally;
    explicit WorldState(unsigned seed,Rule r,int minimum,int cutoff,bool low=true,int gain=96)
        :State(seed,Env{1,1,1,gain}),rule(r) {
        rule.check();
        assert(minimum>=31 && minimum<=100 && cutoff>=8 && cutoff<=128 && cutoff%8==0);
        auto* policy=field<std::int8_t>(w.row,kPolicyAllelesOffset);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            if (low) field<std::int16_t>(w.row,kEnergyOffset)[j]=30;
            for (int a:{0,1}) policy[policy_allele_index(a,5,j)]=cutoff/8-16;
            express_genome(w.row,j);
            genes[j].reset(rule.initial);
            net[j].express(genes[j],rule.by_rank);
        }
        assert(live()==256);
    }
    void arrive(int slot,const LifecycleEventRow& e,uint2 key,bool mutate) {
        // State::birth supplies the exact native UID and cohort bookkeeping.
        // Leave the fixed-width study's extra alleles blank throughout.
        State::birth(slot,e,key,0);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& g=genes[slot];
        for (int a:{0,1}) {
            const auto uid=a ? e.parent_b_id : e.parent_a_id;
            const int j=by_id.at(uid);
            const int c=(bits>>a)&1u;
            assert(j!=slot && w.ids()[j]==uid);
            Strand& s=g.copy[a];
            s=genes[j].copy[c];
            if (mutate) {
                tally.point_changes+=s.mutate(key,e.agent_id,a,rule.point);
                const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
                const int next=move_size(s.size,rule,draw.x);
                tally.up_attempts+=int(draw.x&1023u)<rule.grow;
                tally.down_attempts+=int(draw.x&1023u)>=rule.grow &&
                                    int(draw.x&1023u)<rule.grow+rule.shrink;
                tally.additions+=next>s.size;
                tally.deletions+=next<s.size;
                if (next!=s.size) s.edit(next,rule.duplicate && s.size ? int(high_product(draw.y,unsigned(s.size))) : -1);
            }
            tally.largest=std::max(tally.largest,s.size);
            for (int q=0;q<states;++q) {
                int value=genes[j].silent[q][c];
                if (mutate) value=move_size(value,rule,counter_rng32(key,0x71d102u+q,e.agent_id,a,0));
                g.silent[q][a]=value;
            }
        }
        net[slot].express(g,rule.by_rank);
    }
};
} // growth
}
