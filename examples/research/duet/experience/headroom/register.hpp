// Positive control only. Storage order is supplied by the interpreter.
#pragma once
#include "operator.hpp"

namespace {
namespace headroom {
// First sensor weight and motor coefficients come from Circuit::express.
// No inherited recurrent, skip or auxiliary sensory links are expressed.
inline void shift(Circuit& net,bool muted) {
    net.edges.clear();
    for (int i=0; i<net.size(); ++i) {
        auto& u=net.units[i];
        u.begin=int(net.edges.size());
        if (i) {
            u.sense=0;
            net.edges.push_back({i-1,1});
        }
        u.end=int(net.edges.size());
        if (muted && i>=6) u.out.fill(0);
    }
}

// Point changes left on an expressed address in this transmission.
// A changed weight may still leave both memory and the winner unchanged.
inline int retained(const Strand& parent,const Strand& child,bool muted) {
    const int width=std::min(parent.size,child.size);
    int n=width && child.read(input(0))!=parent.read(input(0));
    for (int i=0; i<width && (!muted || i<6); ++i)
        for (int k=0; k<kActions; ++k)
            n+=child.read(motor(i,k))!=parent.read(motor(i,k));
    assert(n<=1); // only valid for a single proposed change
    return n;
}

struct Sites {
    int positions[kCapacity][7]{};
    int& at(int slot,int age) { return positions[slot][age%7]; }
};

struct SiteAudit {
    long kept{},same_site{},switches{},to_food{},to_rest{},other{};
    long wins{},losses{},credit{},regret{};
    void compare(int action,int alternative,int intake) {
        ++same_site;
        if (action==alternative) return;
        ++switches;
        if (!(action==5 && alternative==0) && !(action==0 && alternative==5)) {
            ++other;
            return;
        }
        to_food+=action==5;
        to_rest+=action==0;
        const int net=(action==5 ? 1 : -1)*(intake-1);
        wins+=net>0;
        losses+=net<0;
        credit+=std::max(net,0);
        regret+=std::max(-net,0);
    }
    void emit() const {
        for (long x:{kept,same_site,switches,to_food,to_rest,other,wins,losses,credit,regret})
            std::cout<<','<<x;
    }
};

struct Register : Budget {
    Sites& record;
    const Habitat& env;
    bool muted;
    SiteAudit audit{};
    int expected[kCapacity]{},fee[kCapacity]{};
    explicit Register(Sites& r,const Habitat& e,bool m)
        :Budget{Growth::blank},record(r),env(e),muted(m) {}

    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        Budget::birth(w,slot,e,key);
        shift(w.net[slot],muted);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int side:{0,1}) {
            const auto parent=side ? e.parent_b_id : e.parent_a_id;
            const auto p=w.by_id.at(parent);
            const auto& original=w.genes[p].copy[(bits>>side)&1u];
            audit.kept+=retained(original,w.genes[slot].copy[side],muted);
        }
    }

    // Read the site at the pre-action hook, after any probe has used
    // the previous entry. No debit or score adjustment. A newborn must
    // collect seven sites before it becomes eligible for a comparison.
    void charge(Arena& z,uint2,int*) {
        for (int j=0; j<kCapacity; ++j) if (z.w.alive(j))
            record.at(j,z.record[j].age)=z.w.positions()[j];
    }

    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        const int resource=field<std::uint16_t>(row,kResourceOffset)[site];
        const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
        const int amount=std::min(resource,4+(abs(int(traits[expressed_trait_index(2,j)]))&3));
        const int intake=bad ? -amount : amount;
        expected[j]=action==5 ? intake : 0;
        const auto& h=z.record[j];
        if (h.age<7 || record.at(j,h.age)!=site) return;
        const auto tick=field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick];
        assert(h.back(7)==env.cue(site,tick+32-7));
        const auto& net=z.net[j];
        int score[kActions],val[128];
        h.replay(net,limit,val,128,7,-h.back(7));
        net.scores(val,z.env.gain,score);
        const int other=controller_action(row,j,memory::mask,key,0,score);
        if (muted || net.size()<=6) assert(action==other);
        audit.compare(action,other,intake);
    }
    void realized(int j,int x) const { assert(x==expected[j]); }
};
} // headroom
}
