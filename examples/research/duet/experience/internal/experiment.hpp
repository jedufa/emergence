// A single energy level drives an otherwise ordinary three-unit duet circuit.
// The two-update replay is a measurement or intervention, never a controller input.
#pragma once
#include "../level/study.hpp"
namespace {
namespace internal {
using namespace levels;
static_assert(n==3 && loci==36);

struct Sensor {
    int width, center;
    int operator()(int energy) const {
        // floor((energy-center)/width) with the native sensor's upper cap.
        assert(width>0 && energy>=1 && energy<=32767);
        assert(center>=0 && center<=128);
        return std::min(139,(energy-center + 256*width)/width - 256);
    }
};

inline Hidden replay(const Agent& agent,const History& h,Sensor x,int first,int second,bool recur) {
    auto before=agent.g.next(h.earlier,x(first),1,recur);
    return agent.g.next(before,x(second),1,recur);
}
// Single occupancy and gathering in place make this immediate signed
// harvest identifiable. Validate against every sampled factual decision.
inline int offer(const std::uint8_t* row,int j,bool risk) {
    const auto site=field<std::uint16_t>(row,kPositionOffset)[j];
    const int stock=field<std::uint16_t>(row,kResourceOffset)[site];
    const int trait=field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)];
    const int amount=std::min(stock,4+(std::abs(trait)&3));
    return risk ? -amount : amount;
}

// An exact order pattern over three readings. Equal readings must all
// agree, including at the extremes. Partial matches count as zero.
template<class Choice>
int order(Choice choose,int low,int mid,int high) {
    int up=choose(low,mid)+choose(mid,high)+choose(low,high);
    int down=choose(mid,low)+choose(high,mid)+choose(high,low);
    int same=choose(low,low)+choose(mid,mid)+choose(high,high);
    return (same==0 || same==3) ? (up-down)/3 : 0;
}

struct Checks : Pairs {
    long triplets{},ordered{},inverse{},changed_cut{},gain_repeat{},gain_cut{};
    long safe{},risky{},repeat_safe{},repeat_risky{},cut_safe{},cut_risky{};

    long opposed{},reverse{},new_up{},new_down{},changed{},actual_rise{},actual_fall{};
    void measure(const std::uint8_t* row,int j,uint2 key,std::uint64_t mask,const Agent& a,
                 const History& h,Sensor x,Intervention op,int expected,
                 int intake,int available,bool matched) {
        if (h.seen<2 || !h.food) return;
        const int e=h.to;
        // Development used symmetric deviations from E. In the main
        // assay, a nonempty gather gives E = previous - 1 + intake.
        const int d=matched ? std::abs(intake) : std::abs(e-h.from);
        const int low=e+matched-d, high=e+matched+d;
        if (d<=int(matched) || low<1 || high>32767) return;
        if (matched) assert(e==h.from-1+intake);
        ++paired;
        visible+=x(low)!=x(high);
        const auto choice=[&](int first,int second) {
            const auto v=replay(a,h,x,first,second,op!=cut);
            int extra[kActions];
            a.g.scores(v,96,extra);
            const int action=controller_action(row,j,mask,key,0,extra);
            if (expected>=0 && first==h.from && second==e) assert(v==a.h && action==expected);
            return int(action==5);
        };
        // Same live native inputs and earlier state throughout. Vary one
        // of the two circuit readings at a time around the actual current E.
        const int u=choice(low,e), v=choice(high,e);
        const int l=choice(e,high), f=choice(e,low);
        up+=u>v;
        down+=u<v;
        both+=u&&v;
        neither+=!u&&!v;
        new_up+=l>f;
        new_down+=l<f;
        opposed+=u>v && l>f;
        reverse+=u<v && l<f;
        if (matched && x(low)<x(e) && x(e)<x(high)) {
            ++triplets;
            const int direction=order(choice,low,e,high);
            ordered+=direction>0;
            inverse+=direction<0;
        }
        if (expected<0) return;  // A fixed-grid founder probe has no actual action.
        const int diff=int(expected==5)-choice(e,e);
        changed+=diff!=0;
        actual_rise+=(e>h.from)*diff;
        actual_fall+=(e<h.from)*diff;
        if (op==cut) assert(!diff && u==v);
        if (matched) {
            // One-decision cut and repeat on the same live trajectory.
            // Signed intake excludes movement, maintenance and reproduction.
            int extra[kActions];
            a.g.scores(a.g.next({},x(e),1,false),96,extra);
            const int change=int(expected==5)-int(controller_action(row,j,mask,key,0,extra)==5);
            if (op==cut) assert(!change);
            changed_cut+=change!=0;
            safe+=available>0;
            risky+=available<0;
            repeat_safe+=(available>0)*diff;
            repeat_risky+=(available<0)*diff;
            cut_safe+=(available>0)*change;
            cut_risky+=(available<0)*change;
            gain_repeat+=available*diff;
            gain_cut+=available*change;
        }
    }
    void emit_more() const {
        for (auto k : {triplets,ordered,inverse,changed_cut,gain_repeat,gain_cut,
                       safe,risky,repeat_safe,repeat_risky,cut_safe,cut_risky})
            std::cout << ',' << k;
    }
    void emit() const {
        Pairs::emit();
        std::cout << ',' << opposed << ',' << reverse << ',' << new_up << ',' << new_down
                  << ',' << changed << ',' << actual_rise << ',' << actual_fall;
    }
};

struct Experiment {
    Sensor x;
    bool matched{};
    int previous[kCapacity]{};
    History h[kCapacity]{};
    Observation m{};
    Checks a{};
    bool gained[kCapacity]{};
    void run(State& z,const WorldRisk& env,int steps,int risk,int minimum,int mutation,
             Intervention op,bool observe,bool food_only=false) {
        assert(minimum==31 || minimum==60);
        assert(z.env.gain==96 && (mutation==8 || !mutation));
        assert(op==intact || op==cut || op==repeat || op==blank);
        assert(!observe || (!mutation && (op==intact || op==cut)));
        assert(!food_only || op==repeat);
        const bool trace=observe || op==repeat;
        const auto active=laws | std::uint64_t(kSymmetricJungle);
        const auto mask=mutation ? active : (active & ~kMutation);
        z.reset();
        m={};
        a={};
        auto& w=z.w;
        int score[kCapacity*kActions],intake[kCapacity],actions[kCapacity];
        int old[kCapacity],site[kCapacity],expected[kCapacity],available[kCapacity];
        std::uint64_t uid[kCapacity];
        std::uint8_t spoiled[kSites]{};
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto start=w.header()[kBirthCount];
        for (int k=0;k<steps && z.live();++k) {
            const auto tick=w.header()[kNextAbsoluteTick];
            ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),4);
            const auto key=rng_tick_key(w.header(),tick);
            ++m.t;
            m.decisions+=z.live();
            for (int j=0;j<kCapacity;++j) {
                site[j]=-1;
                if (!w.alive(j)) continue;
                uid[j]=w.ids()[j];
                old[j]=e[j];
                site[j]=w.positions()[j];
                const auto& agent=z.agents[j];
                const auto& r=h[j];
                if (trace && r.seen>=2) {
                    assert(r.to==old[j] && replay(agent,r,x,r.from,r.to,op!=cut)==agent.h);
                }
                const bool replace=op==repeat && r.seen>=2 && (!food_only || r.food);
                const auto state=replace ? replay(agent,r,x,r.to,r.to,true) : agent.h;
                agent.g.scores(state,96,score+j*kActions);
                spoiled[site[j]]=env.bad(site[j],tick,risk);
                m.bad_sites+=spoiled[site[j]];
            }
            const bool check=observe && tick%19==7;
            if (check) {
                alignas(64) std::uint8_t shadow[kStateBytes];
                std::memcpy(shadow,w.row,kStateBytes);
                for (int i=0;i<kSites;++i) (void)update_site(shadow,i,tick,key,mask,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
                    ++a.checked;
                    expected[j]=controller_action(shadow,j,mask,key,0,score+j*kActions);
                    available[j]=offer(shadow,j,spoiled[site[j]]);
                    a.measure(shadow,j,key,mask,z.agents[j],h[j],x,op,expected[j],
                              previous[j],available[j],matched);
                }
            }
            advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
                w.events,kEventRowsPerTick,&w.count,1,mask,minimum,nullptr,spoiled,actions,score,intake);
            assert(w.header()[kStatus]==0 && w.header()[kNextAbsoluteTick]==tick+1);
            assert(w.header()[kActiveCount]+w.header()[kDeathCount]==kInitialPopulation+w.header()[kBirthCount]);
            split_fee(z,actions);
            z.by_id.resize(w.header()[kNextAgentId]);
            for (int j=0;j<kCapacity;++j) {
                if (site[j]>=0) {
                    if (check) {
                        assert(expected[j]==actions[j]);
                        assert(intake[j]==(actions[j]==5 ? available[j] : 0));
                    }
                    if (actions[j]==5) {
                        ++m.gathers;
                        m.risky_attempts+=spoiled[site[j]];
                    }
                    if (intake[j]) assert(actions[j]==5 && (intake[j]<0)==bool(spoiled[site[j]]));
                    if (intake[j]>0) { m.positive+=intake[j]; ++z.m.good; }
                    if (intake[j]<0) { m.negative-=intake[j]; ++z.m.bad; }
                    if (w.alive(j) && w.ids()[j]==uid[j]) {
                        auto& agent=z.agents[j];
                        if (trace) {
                            h[j].add(agent,old[j],e[j],intake[j]);
                            previous[j]=intake[j];
                        }
                        if (intake[j]>0 && e[j]>old[j]) gained[j]=true;
                        agent.h=agent.g.next(agent.h,op==blank ? 0 : x(e[j]),1,op!=cut);
                    }
                }
                const auto& event=w.events[kCapacity+j];
                if (event.event_kind==2) {
                    for (auto id : {event.parent_a_id,event.parent_b_id}) {
                        const int parent=z.by_id.at(id);
                        if (z.agents[parent].born) assert(gained[parent]);
                    }
                    z.birth(j,event,key,mutation);
                    gained[j]=false;
                    h[j]={};
                    previous[j]=0;
                    assert(z.agents[j].h==Hidden{});
                }
            }
        }
        assert(long(w.header()[kBirthCount]-start)==z.m.births);
        assert(a.paired==a.up+a.down+a.both+a.neither);
    }
};
}
}
