// Development comparison. No changes to the protocol's original observation loop.
#pragma once
#include "../report.hpp"

namespace {
namespace levels {
enum Reading { change, change_bias, silent, bias, native, centered, coarse, fine, raw };
enum Intervention { intact, blank, zero, cut, stale, repeat };
constexpr const char* names[] = {"change","change_bias","silent","bias","native","centered","coarse","fine","raw"};

int level(int e, Reading model) {
    // Match the native controller's energy feature, including its high cap.
    const int bin=clamp_i8(e/8-16);
    switch (model) {
        case silent: case bias: return 0;
        case native: return bin;
        case centered: return bin+12;
        case coarse: return clamp_int(bin+12,-1,1);
        case fine: return clamp_int(e-32,-3,3);
        case raw: return e-32;
        default: std::abort();
    }
}

// A diagnostic replay holds the earlier state and the current reading fixed.
// The two observations need to belong to the same continuously living agent.
struct History {
    Hidden earlier{},latest{};
    int from{},to{},seen{};
    bool food{};
    void add(const Agent& a,int old,int ending,int intake) {
        if (seen) assert(to==old);
        earlier=latest;
        latest=a.h;
        from=old;
        to=ending;
        food=intake!=0;
        ++seen;
    }
    Hidden read(const Genes& g,int previous,Reading model,bool recur=true) const {
        return g.next(g.next(earlier,level(previous,model),1,recur),level(to,model),1,recur);
    }
};

struct Pairs {
    long checked{},paired{},visible{},up{},down{},both{},neither{};
    void emit() const {
        std::cout << ',' << checked << ',' << paired << ',' << visible << ','
                  << up << ',' << down << ',' << both << ',' << neither;
    }
    void compare(const std::uint8_t* row,int j,uint2 key,const Agent& a,const History& h,
                 Reading model,bool recur,int distance,int expected=-1,
                 std::uint64_t mask_laws=laws & ~kMutation) {
        assert(distance>0 && h.to-distance>=1 && h.to+distance<=32767);
        ++paired;
        visible+=level(h.to-distance,model)!=level(h.to+distance,model);
        unsigned mask=0;
        for (int i:{0,1}) {
            const int previous=h.to+(i ? -distance : distance);
            const auto state=h.read(a.g,previous,model,recur);
            int extra[kActions];
            a.g.scores(state,96,extra);
            const int action=controller_action(row,j,mask_laws,key,0,extra);
            if (expected>=0 && previous==h.from) assert(state==a.h && action==expected);
            mask|=unsigned(action==5)<<i;
        }
        neither+=mask==0;
        down+=mask==1;
        up+=mask==2;
        both+=mask==3;
        if (!recur) assert(mask==0 || mask==3);
    }
};

// Optional strict ecology. The serial kernel initially transfers 30 from
// each parent and 60 to the child. Rebalance the same family before anyone
// reads energy, without affecting which matings committed.
inline void split_fee(State& z,const int* actions) {
    auto& w=z.w;
    auto* e=field<std::int16_t>(w.row,kEnergyOffset);
    for (int j=0;j<kCapacity;++j) {
        const auto& birth=w.events[kCapacity+j];
        if (birth.event_kind!=2) continue;
        assert(w.alive(j) && w.ids()[j]==birth.agent_id && e[j]==60);
        for (auto uid:{birth.parent_a_id,birth.parent_b_id}) {
            const int p=z.by_id.at(uid);
            assert(w.alive(p) && w.ids()[p]==uid && actions[p]==0);
            assert(e[p]>=1 && e[p]<=32767-15);
            e[p]=std::int16_t(e[p]+15);
        }
        e[j]=30;
    }
}

struct Observer : Rig {
    History history[kCapacity]{};
    Pairs pairs{};
    void update(Agent& agent, int j, Reading model, Intervention op, int prior, int ending) {
        const int d=(ending>prior)-(ending<prior);
        prev[j]=d;  // descriptive counts only
        int x=(model==change || model==change_bias) ? d : level(ending,model);
        const int y=model!=change && model!=silent && op!=zero;
        if (op==stale) std::swap(x,lag[j]);
        if (op==blank || op==zero) x=0;
        agent.h=agent.g.next(agent.h,x,y,op!=cut);
    }

    // Mirror Rig::play for one unit of extra clearance per tick. The masks,
    // information timing, reproduction and environment all use the same kernel.
    void run(State& z,const WorldRisk& env,int steps,int risk,int mutation,
             Reading model, Intervention op=intact, bool observe=false, bool strict=false) {
        assert(mutation==8 || mutation==0);
        assert(!observe || (!mutation && (op==intact || op==cut)));
        const bool trace=observe || op==repeat;
        const auto active=laws | (strict ? std::uint64_t(kSymmetricJungle) : 0u);
        if (trace) assert((model==raw || model==centered) && z.env.gain==96);
        pairs={};
        z.reset();
        m={};
        auto& w=z.w;
        int score[kCapacity*kActions],intake[kCapacity],actions[kCapacity];
        int old[kCapacity],site[kCapacity];
        std::uint64_t uid[kCapacity];
        std::uint8_t spoiled[kSites]{};
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto start=w.header()[kBirthCount];
        for (int k=0;k<steps && z.live();++k) {
            const auto tick=w.header()[kNextAbsoluteTick];
            auto* trash=field<std::uint16_t>(w.row,kWasteOffset);
            if (strict) ecology::diffuse(trash,4);
            else for (int i=0;i<kSites;++i) trash[i]-=trash[i]!=0;
            const auto key=rng_tick_key(w.header(),tick);
            ++m.t;
            m.decisions+=z.live();
            for (int j=0;j<kCapacity;++j) {
                site[j]=-1;
                if (!w.alive(j)) continue;
                uid[j]=w.ids()[j];
                old[j]=e[j];
                site[j]=w.positions()[j];
                const auto& a=z.agents[j];
                const auto& h=history[j];
                if (trace && h.seen>=2) {
                    assert(h.to==old[j] && h.read(a.g,h.from,model,op!=cut)==a.h);
                }
                const auto state=op==repeat && h.seen>=2 ? h.read(a.g,h.to,model) : a.h;
                a.g.scores(state,z.env.gain,score+j*kActions);
                spoiled[site[j]]=env.bad(site[j],tick,risk);
                m.bad_sites+=spoiled[site[j]];
                ++m.previous[1+prev[j]];
            }
            const bool check=observe && tick%19==7;
            int expected[kCapacity];
            if (check) {
                alignas(64) std::uint8_t shadow[kStateBytes];
                std::memcpy(shadow,w.row,kStateBytes);
                const auto mask=active & ~kMutation;
                for (int i=0;i<kSites;++i) (void)update_site(shadow,i,tick,key,mask,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
                    ++pairs.checked;
                    expected[j]=controller_action(shadow,j,mask,key,0,score+j*kActions);
                    const auto& h=history[j];
                    const int d=std::abs(h.to-h.from);
                    if (h.seen>=2 && h.food && d && h.to-d>=1 && h.to+d<=32767)
                        pairs.compare(shadow,j,key,z.agents[j],h,model,op!=cut,d,expected[j],mask);
                }
            }
            advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
                w.events,kEventRowsPerTick,&w.count,1,mutation ? active : (active & ~kMutation),
                strict ? 31 : 30,nullptr,spoiled,actions,score,intake);
            assert(w.header()[kStatus]==0 && w.header()[kNextAbsoluteTick]==tick+1);
            assert(w.header()[kActiveCount]+w.header()[kDeathCount]==kInitialPopulation+w.header()[kBirthCount]);
            if (strict) split_fee(z,actions);
            z.by_id.resize(w.header()[kNextAgentId]);
            for (int j=0;j<kCapacity;++j) {
                if (site[j]>=0) {
                    if (check) assert(expected[j]==actions[j]);
                    if (actions[j]==5) {
                        ++m.gathers;
                        m.risky_attempts+=spoiled[site[j]];
                        ++m.after[1+prev[j]];
                    }
                    if (intake[j]) assert(actions[j]==5 && (intake[j]<0)==bool(spoiled[site[j]]));
                    if (intake[j]>0) { m.positive+=intake[j]; ++z.m.good; }
                    if (intake[j]<0) { m.negative-=intake[j]; ++z.m.bad; }
                    if (w.alive(j) && w.ids()[j]==uid[j]) {
                        if (trace) history[j].add(z.agents[j],old[j],e[j],intake[j]);
                        update(z.agents[j],j,model,op,old[j],e[j]);
                    }
                }
                const auto& event=w.events[kCapacity+j];
                if (event.event_kind==2) {
                    z.birth(j,event,key,mutation);
                    prev[j]=lag[j]=0;
                    if (trace) history[j]={};
                    assert(z.agents[j].h==Hidden{});
                }
            }
        }
        assert(long(w.header()[kBirthCount]-start)==z.m.births);
        assert(m.previous[0]+m.previous[1]+m.previous[2]==m.decisions);
        assert(m.after[0]+m.after[1]+m.after[2]==m.gathers);
    }
};
}  // namespace levels
}  // namespace
