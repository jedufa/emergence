// Memory transmission only. Use with growth::play and mutation disabled.
#pragma once
#include "../random_pair/setup.hpp"

namespace {
namespace linkage {
using namespace draw;
#include "../origin_link/no_new/inherit.hpp"

enum Law { whole, rare, rows, block, inactive };
constexpr const char* names[] = {"whole","rare","rows","block","silent"};

inline bool switch_row(Law law,uint2 key,std::uint64_t child,int side,int row) {
    assert(row>0 && row<6);
    if (law==whole) return false;
    const auto value=counter_rng32(key,0x71d56fu,child,side,law==block ? 1 : row);
    return (value&7u)<(law==rare ? 1u : 4u);
}

struct Dose {
    long eligible{},joint{},switched{},changed{},loci{},copies{},mosaics{};
    long expressed{},audited_children{},scores{},choices{},food{};

    void emit() const {
        for (long x:{eligible,joint,switched,changed,loci,copies,mosaics,expressed,
                     audited_children,scores,choices,food}) std::cout<<','<<x;
    }
};

// Strand 's' is already the ordinary intact transmission. Row k owns
// both directions of all links between k and a lower-numbered unit.
inline void send(Strand& s,const Strand& other,Law law,uint2 key,
                 std::uint64_t child,int side,Dose& q) {
    const int common=std::min(s.size,other.size);
    const auto initial=q.loci;
    q.joint+=common>=3;
    for (int i=1;i<common;++i) {
        ++q.eligible;
        if (!switch_row(law,key,child,side,i)) continue;
        ++q.switched;
        const auto start=q.loci;
        auto move=[&](int k) {
            q.loci+=s.bases[k]!=other.bases[k];
            s.bases[k]=other.bases[k];
        };
#ifdef ROW_REFERENCE
        // Traverse by named addresses, including even inactive links.
        move(rank(i));
        move(link(i,i));
        for (int j=0;j<i;++j) move(link(j,i));
        if (law!=inactive) {
            move(input(i));
            for (int j=0;j<i;++j) move(link(i,j));
            for (int k=0;k<kActions;++k) move(motor(i,k));
        }
#else
        for (int k=length(i);k<length(i+1);++k) {
            const int pos=k-length(i);
            if (law!=inactive || pos==1 || k==length(i+1)-1 ||
                (pos>=10 && pos%2==0)) move(k);
        }
#endif
        q.changed+=q.loci>start;
    }
    if (q.loci!=initial) {
        ++q.copies;
        q.mosaics+=s.bases!=other.bases;
    }
}

inline bool same(const Circuit& a,const Circuit& b) {
    assert(a.size()==b.size());
    if (a.edges.size()!=b.edges.size()) return false;
    for (int i=0;i<a.size();++i) {
        const auto& x=a.units[i];
        const auto& y=b.units[i];
        if (x.sense!=y.sense || x.out!=y.out || x.end!=y.end) return false;
    }
    for (std::size_t k=0;k<a.edges.size();++k) {
        auto x=a.edges[k],y=b.edges[k];
        if (x.from!=y.from || x.weight!=y.weight) return false;
    }
    return true;
}

struct Watcher : Tracker {
    Law law;
    NoNew check{true};
    Dose dose{};
    bool changed[kCapacity]{};
    Circuit plain[kCapacity];
    explicit Watcher(Law mode):Tracker(128),law(mode) {}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        check.observe_birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& g=z.genes[j];
        const auto before=dose.copies;
        for (int side:{0,1}) {
            const auto pid=side ? e.parent_b_id : e.parent_a_id;
            const auto& parent=z.genes[z.by_id.at(pid)];
            const auto c=(bits>>side)&1u;
            auto& strand=g.copy[side];
            send(strand,parent.copy[1-c],law,key,e.agent_id,side,dose);
            assert(strand.size==parent.copy[c].size);
        }
        changed[j]=false;
        if (before!=dose.copies) {
            plain[j]=z.net[j];
            z.net[j].express(g,false);
            changed[j]=!same(z.net[j],plain[j]);
            dose.expressed+=changed[j];
            assert(law!=inactive || !changed[j]);
        }
        Tracker::birth(z,j,e,key);
    }

    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Tracker::value(z,j,row,key,action,bad);
        if (!changed[j]) return;
        ++dose.audited_children;
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        int tmp[6],actual[kActions],other[kActions];
        h.replay(net,limit,tmp,6);
        assert(std::equal(net.h.begin(),net.h.end(),tmp));
        net.scores(tmp,z.env.gain,actual);
        h.replay(plain[j],limit,tmp,6);
        plain[j].scores(tmp,z.env.gain,other);
        const int chosen=controller_action(row,j,memory::mask,key,0,other);
        const bool changed_score=!std::equal(actual,actual+kActions,other);
        assert(changed_score || action==chosen);
        dose.scores+=changed_score;
        dose.choices+=action!=chosen;
        dose.food+=(action==5)!=(chosen==5);
    }
};
}
}
