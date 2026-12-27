// Look forward from a mutation at birth, without access to later survival.
#include "../launch/start.hpp"
using namespace launch;

namespace {
enum Arm { intact, first, repeated };
constexpr int horizon=72000, rise=57600;
constexpr Rule rule{0,6,24,24,8,false,false,0};
constexpr const char* arms[]={"intact","first","repeated"};

// Only the energy term in the native controller changes in this private
// test. For a selected case, check it against writing the hypothetical
// energy into a byte-for-byte copy of the native world.
int battery(Arena& z,int j,uint2 key,const Circuit& c,bool check=false) {
    if (c.edges.empty()) return 0;
    const auto* row=z.w.row;
    assert(field<std::int16_t>(row,kEnergyOffset)[j]==30);
    const auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
    int response=0;
    for (int end:{24,40,56,72,88,104}) {
        for (int sign:{1,-1}) {
            int score[kActions],val[128];
            Trace trial{};
            for (int t=1;t<=6;++t) trial.push(t==5 ? end+1-6*sign : end);
            trial.replay(c,limit,val,128);
            c.scores(val,z.env.gain,score);
            int direct=-1;
            if (check) {
                alignas(64) std::uint8_t twin[kStateBytes];
                std::memcpy(twin,row,kStateBytes);
                field<std::int16_t>(twin,kEnergyOffset)[j]=end;
                direct=controller_action(twin,j,memory::mask,key,0,score);
            }
            for (int a=0;a<kActions;++a) {
                const auto packed=std::uint32_t(policy[expressed_policy_index(a,0,j)]);
                const auto weight=std::int8_t((packed>>8)&255u);
                score[a]+=int(weight)*(end/8-30/8);
            }
            const auto chosen=controller_action(row,j,memory::mask,key,0,score);
            assert(!check || direct==chosen);
            if (chosen==5) response+=sign;
        }
    }
    return response;
}

struct Candidate {
    int strand=-1,site=-1,old{},now{},with{},without{};
    Circuit counter;
};

Candidate select(Arena& z,int j,uint2 key,const Strand* parent[2]) {
    const auto& g=z.genes[j];
    const auto& net=z.net[j];
    if (net.edges.empty()) return {};
    int score=0;
    bool assessed=false;
    for (int k:{0,1}) {
        const auto& before=parent[k]->bases;
        const auto& after=g.copy[k].bases;
        const int retained=int(std::min(before.size(),after.size()));
        for (int site=0;site<retained;++site) {
            if (before[site]==after[site]) continue;
            assert(std::abs(before[site]-after[site])==1);
            if (!assessed) {
                score=battery(z,j,key,net);
                if (score<=0) return {};
                assessed=true;
            }
            Pair reverted=g;
            reverted.copy[k].bases[site]=before[site];
            Circuit counter;
            counter.express(reverted,false);
            const int other=battery(z,j,key,counter);
            if (other<=0)
                return {k,site,before[site],after[site],score,other,std::move(counter)};
        }
    }
    return {};
}

struct Watch {
    Arm arm;
    int eligible{},prevented{};
    int birth_step{},uid{},slot=-1,address{},side{},old{},now{},with{},without{};
    int children{},transfers{},decisions{},flips{},first_flip{};
    bool tagged[kCapacity][2]{};
    Circuit alternative;
    explicit Watch(Arm a):arm(a) {}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto t=e.absolute_tick+1;
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const Strand* parents[2];
        auto& g=z.genes[j];
        const auto id=e.agent_id;
        bool direct=false;
        for (int a:{0,1}) {
            const auto pid=a ? e.parent_b_id : e.parent_a_id;
            const int parent=z.by_id.at(pid),source=(bits>>a)&1u;
            assert(parent!=j && z.w.alive(parent) && z.w.ids()[parent]==pid);
            parents[a]=&z.genes[parent].copy[source];
            if (pid==unsigned(uid)) direct=true;
            tagged[j][a]=tagged[parent][source] && address<int(g.copy[a].bases.size());
            if (tagged[j][a]) {
                assert(uid && address<int(parents[a]->bases.size()));
                ++transfers;
            }
        }
        children+=direct;
        if (t>rise) return;
        auto event=select(z,j,key,parents);
        if (event.strand<0) return;
        ++eligible;
        const bool block=arm==repeated || (arm==first && eligible==1);
        if (eligible==1) {
            birth_step=t;
            uid=id;
            slot=j;
            address=event.site;
            side=event.strand;
            old=event.old;
            now=event.now;
            with=event.with;
            without=event.without;
            assert(z.record[j].age==0 && z.w.ids()[j]==id);
            assert(battery(z,j,key,z.net[j],true)==with);
            assert(battery(z,j,key,event.counter,true)==without);
            tagged[j][side]=true;
            alternative=block ? z.net[j] : event.counter;
        }
        if (block) {
            ++prevented;
            g.copy[event.strand].bases[event.site]=event.old;
            z.net[j].express(g,false);
            assert(battery(z,j,key,z.net[j])==event.without);
        }
    }

    // One-step interventions on this carrier's actual history. The
    // counterfactual action never enters the native world.
    void after(Arena& z,std::uint64_t t) {
        if (!uid || !z.w.alive(slot) || z.w.ids()[slot]!=unsigned(uid) || t+1==horizon)
            return;
        const auto tick=z.w.header()[kNextAbsoluteTick];
        assert(t+1==tick && tick==unsigned(birth_step+decisions));
        alignas(64) std::uint8_t shadow[kStateBytes];
        std::memcpy(shadow,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(shadow,kWasteOffset),4);
        const auto key=rng_tick_key(z.w.header(),tick);
        for (int i=0;i<kSites;++i) (void)update_site(shadow,i,tick,key,memory::mask,nullptr,false);
        const auto& trace=z.record[slot];
        assert(trace.age==decisions);
        auto pick=[&](const Circuit& c,bool factual) {
            int h[128],score[kActions];
            trace.replay(c,limit,h,128);
            if (factual) assert(std::equal(c.h.begin(),c.h.end(),h));
            c.scores(h,z.env.gain,score);
            return controller_action(shadow,slot,memory::mask,key,0,score);
        };
        ++decisions;
        if (pick(z.net[slot],true)!=pick(alternative,false)) {
            ++flips;
            if (!first_flip) first_flip=tick+1;
        }
    }

    void emit(Arena& z) {
        int copies=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
            for (int side:{0,1}) if (tagged[j][side]) {
                assert(uid && address<int(z.genes[j].copy[side].bases.size()));
                ++copies;
            }
        for (int value:{birth_step,uid,address,side,old,now,with,without,
                         eligible,prevented,children,transfers,decisions,flips,first_flip,copies})
            std::cout << ',' << value;
    }
};
}
#ifndef PROSPECTIVE_TEST
int main() {
    unsigned seed;
    int a;
    if (!(std::cin>>seed>>a) || a<0 || a>2) return 2;
    auto z=create(seed,forager,true,true,rule);
    const Habitat env(seed,energy,1,1023,60);
    Watch watch{Arm(a)};
    Test test;
    test.inspect=true;
    for (int part=1;part<=28;++part) {
        const auto start=z->w.header()[kNextAbsoluteTick];
        const auto q=play(*z,env,part<=24 ? 2400 : 3600,part<=24 ? 144 : 384,true,test,watch);
        assert(start+q.ticks==z->w.header()[kNextAbsoluteTick]);
        std::cout << seed << ',' << arms[a] << ',' << part << ',' << start;
        watch.emit(*z);
        q.emit();
    }
    return std::cout.flush() ? 0 : 1;
}
#endif
