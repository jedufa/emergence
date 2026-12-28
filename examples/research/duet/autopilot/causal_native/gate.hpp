#pragma once
#include <cassert>
#include <cstdint>
namespace causal_gate {
constexpr int prefix_ticks=57600, horizon=96;
enum Operation { sham, reserve, cancel, extra, escrow, refund, pay_a, pay_b,
                 refund_a, refund_b, no_mating, no_mating_a, no_mating_b, rest };
struct Birth {
    int tick{},uid{},a{},b{},site{},energy_a{},energy_b{};
    bool operator==(const Birth&) const = default;
};
struct Death {
    int t{},uid{},site{},energy{},causes{};
};
struct Treatment {
    int op{},at{};
    Birth target{};
    int relay{}; // -1/-2 flip A/B's first stored reading. +1/+2 exclude A/B from one mating tick.
    int reading(std::uint64_t id,std::uint64_t tick,int actual) const {
        if(!hit || tick+1!=unsigned(prefix_ticks+target.tick)) return actual;
        if(relay==-1 && id==unsigned(target.a)) return actual+(charge(true)?15:-15);
        if(relay==-2 && id==unsigned(target.b)) return actual+(charge(false)?15:-15);
        return actual;
    }
    bool hit{},committed{};
    int next_id{},after_a{},after_b{},sensor_a{},sensor_b{};
    int forced{},changed{},proposed{-1};
    Death deaths[512]{};

    bool drop() const {
        return op==reserve || op==cancel || op==escrow || op==pay_a || op==pay_b;
    }
    int charge(bool a) const {
        if(drop()) return (op==escrow || op==(a ? pay_a : pay_b)) ? 15 : 0;
        return (op==refund || op==(a ? refund_a : refund_b)) ? 0 : 15;
    }
    bool select(std::uint64_t clock,std::uint64_t child,std::uint64_t a,std::uint64_t b,
                int site,int ea,int eb) {
        if (hit || !target.uid || clock+1!=unsigned(prefix_ticks+target.tick) ||
            child!=unsigned(target.uid)) return false;
        hit=target==Birth{target.tick,int(child),int(a),int(b),site,ea,eb};
        return hit;
    }
    int actual_charge(std::uint64_t id,std::uint64_t step) const {
        if (hit && step==unsigned(prefix_ticks+target.tick)) {
            if(id==unsigned(target.a)) return charge(true);
            if(id==unsigned(target.b)) return charge(false);
        }
        return 15;
    }
    bool barred(std::uint64_t id,std::uint64_t tick) const {
        if (!hit || (at && tick+1!=unsigned(prefix_ticks+at)) || tick<unsigned(prefix_ticks+target.tick)) return false;
        return (relay==1 && id==unsigned(target.a)) ||
               (relay==2 && id==unsigned(target.b)) ||
               (op==no_mating && id==unsigned(target.uid)) ||
               (op==no_mating_a && id==unsigned(target.a)) ||
               (op==no_mating_b && id==unsigned(target.b));
    }
    bool force(std::uint64_t id,std::uint64_t tick) const {
        return hit && (!at || tick+1==unsigned(prefix_ticks+at)) && op==rest && id==unsigned(target.uid) &&
               tick>=unsigned(prefix_ticks+target.tick);
    }
    void died(int slot,std::uint64_t tick,std::uint64_t id,int site,int energy,
              bool hurt,bool old) {
        deaths[slot]={int(tick+1)-prefix_ticks,int(id),site,energy,
                      int(energy<=0)+2*int(hurt)+4*int(old)};
    }
};
static Treatment request;
}
