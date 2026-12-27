#pragma once
#include "genome.hpp"
namespace {
namespace growth {
enum Field { energy, signal, interleaved };
struct Habitat {
    unsigned seed;
    Field kind;
    int delay;
    int bound;
    int minimum;
    int direction;
    WorldRisk ordinary;
    explicit Habitat(unsigned s,Field kind,int d,int b,int m,int sign=1)
        :seed(s),kind(kind),delay(d),bound(b),minimum(m),direction(sign),ordinary(s,8) {
        assert(kind>=energy && kind<=interleaved && d>=1 && d<=32 &&
               (b==1 || b==limit) && m>=31 && m<=100 && abs(direction)==1 && (kind==signal || direction==1));
    }
    int cue(int site,std::uint64_t clock) const {
        return (counter_rng32({seed,1u},0x71d111u,site,clock,0)&1u) ? 1 : -1;
    }
    bool spoiled(int site,std::uint64_t tick,int risk) const {
        if (kind==energy) return ordinary.bad(site,tick,risk);
        if (kind==interleaved) {
            // D independent subseries per site, each with its own 8-visit block phase.
            const auto phase=unsigned(tick%delay);
            const auto offset=counter_rng32({seed,1u},0x71d114u,site,phase,0)&7u;
            const auto block=(tick/delay+offset)/8;
            return int(counter_rng32({seed,1u},0x71d115u,site,block,phase)&1023u)<risk;
        }
        // The extra 32 gives every site a prehistory, including tick 0.
        const int forecast=cue(site,tick+32-delay);
        return forecast!=direction &&
            int(counter_rng32({seed,1u},0x71d112u,site,tick,0)&1023u)<risk;
    }
};

struct Trace {
    std::array<int,128> value{};
    // Site and realized harvest amounts are read only by the observer.
    int sites[2]{}, amounts[2]{}, fees[2]{};
    int age{};
    void push(int x,int site=-1,int amount=0,int fee=0) {
        sites[age%2]=site;
        amounts[age%2]=amount;
        fees[age%2]=fee;
        value[age%128]=x;
        ++age;
    }
    int back(int lag) const {
        assert(lag>=1 && lag<=128 && lag<=age);
        return value[(age-lag)%128];
    }
    // A strictly ordered graph has forgotten all inputs older than its width.
    // Reconstruct from actual observations, never from site truth or future data.
    void replay(const Circuit& net,int bound,int* out,int keep,int change=0,int replacement=0,
                bool pad=false) const {
        const int width=net.size();
        if (!width) return;
        if (width<0 || width>128) std::abort();
        assert(keep>=0 && (!pad || keep));
        int a[2][128];
        std::fill_n(a[0],width,0);
        int prev=0;
        for (int i=std::min({net.size(),age,pad ? net.size() : keep});i>=1;--i) {
            net.apply(a[prev],a[1-prev],i==change ? replacement : back(std::min(i,keep)),bound);
            prev=1-prev;
        }
        std::copy_n(a[prev],width,out);
    }
};

struct Arena : WorldState {
    using WorldState::WorldState;
    Trace record[kCapacity]{};
};

struct ReadingCounts {
    long ticks{},decisions{},good{},bad{},earned{},lost{},gathers{},risk{},altered{};
    long checks{},probes{},different{},favors{},avoids{},same{},weak{};
    long births{},breeders{},active{},wide{},deep{},silent{},links{},copied{};
    long power{},silent_power{},masked{}; // historical padding column in pilot tables
    int largest{},oldest{};
    Tally changes{};
    void emit() const {
        for (long v:{ticks,decisions,good,bad,earned,lost,gathers,risk,altered,
                checks,probes,different,favors,avoids,same,weak,births,breeders,active,wide,deep,
                silent,links,copied,power,silent_power,masked,long(largest),long(oldest),
                changes.additions,changes.deletions,changes.point_changes,
                changes.up_attempts,changes.down_attempts,long(changes.largest)}) std::cout << ',' << v;
        std::cout << '\n';
    }
    void census(Arena& z,int need) {
        births=z.m.births;
        breeders=z.m.breeders;
        changes=z.tally;
        assert(breeders<=births && changes.additions+changes.deletions<=2*births);
        active=z.live();
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.genes[j];
            const auto& net=z.net[j];
            const int d=net.depth();
            assert(net.size()==g.size() && d<=net.size());
            wide+=net.size()>=need;
            power+=net.size();
            links+=net.edges.size();
            copied+=g.copy[0].size+g.copy[1].size;
            deep+=d>=need;
            oldest=std::max(oldest,d);
            largest=std::max(largest,net.size());
            for (const auto& pair:g.silent) {
                silent+=std::max(pair[0],pair[1])>=need;
                silent_power+=std::max(pair[0],pair[1]);
            }
        }
        assert(deep<=wide && wide<=active && silent<=active*states);
    }
};

struct Test {
    int keep=128;    // allow only this many most recent observations at scoring
    int replace=0;   // target age for a substitution
    bool substitute=false;  // alternate site-sign stream at that age
    bool inspect=false;
    int from=1;      // which newer reading to copy to the targeted lag
    bool pad=false;   // repeat the oldest accessible reading instead of supplying zeros
    int constant=32;  // native feature 0, unless explicitly rescaled in the founder study
};

// Replace only the constant multiplier at scoring. Do not edit the native row,
// packed expression or either strand. The low lane of group 0 is feature 0.
inline void adjust_constant(const std::uint8_t* row,int j,int constant,int* score) {
    if (constant==32) return;
    const auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a) {
        const auto lane=std::int8_t(policy[expressed_policy_index(a,0,j)]&255);
        score[a]+=(constant-32)*int(lane);
    }
}

// Optional matched sign probes. Substitute the older observation in a
// single decision. Keep native features, site, key and later inputs fixed.
template<class Environment>
inline void inspect(const Arena& z,const Environment& env,int j,const std::uint8_t* row,
                    uint2 key,const int* factual,ReadingCounts& q,int constant=32) {
    const auto& net=z.net[j];
    const auto& h=z.record[j];
    assert(env.kind==signal || env.delay<=2);
    ++q.checks;
    const int lag=env.delay+(env.kind!=signal);
    if (h.age<lag) return;
    int amount=0,after=0,debit=1;
    if (env.kind!=signal) {
        // The opposite outcome is a controlled input perturbation, not
        // a second factual history. Keep every other reading fixed.
        const int a=(h.age-env.delay)%2;
        amount=h.amounts[a];
        debit+=h.fees[a];
        after=h.back(env.delay);
        const int prior=h.back(lag);
        if (h.sites[a]!=field<std::uint16_t>(row,kPositionOffset)[j] || abs(amount)<=debit ||
            prior+amount-debit!=after || after+debit-abs(amount)<1 ||
            after+debit+abs(amount)>limit) return;
    }
    ++q.probes;
    int adj[kActions],val[128],act[2];
    for (int k:{0,1}) {
        int sign=2*k-1;
        const int x=env.kind==signal ? sign : after+debit-sign*abs(amount);
        h.replay(net,env.bound,val,128,lag,x);
        net.scores(val,z.env.gain,adj);
        adjust_constant(row,j,constant,adj);
        if (h.back(lag)==x) {
            assert(std::equal(net.h.begin(),net.h.end(),val));
            assert(std::equal(adj,adj+kActions,factual));
        }
        act[k]=controller_action(row,j,memory::mask,key,0,adj);
    }
    assert(env.kind==signal || h.back(lag)==after+debit-amount);
    q.different+=act[0]!=act[1];
    const bool safe=act[env.direction==1]==5;
    const bool unsafe=act[env.direction!=1]==5;
    q.favors+=safe && !unsafe;
    q.avoids+=unsafe && !safe;
    q.same+=safe==unsafe;
    q.weak+=net.size()<lag;
    if (net.size()<lag) assert(act[0]==act[1]);
}

template<class Observer, class Environment>
ReadingCounts play(Arena& z,const Environment& env,int ticks,int risk,bool mutate,
                 Test test,Observer& observer) {
    assert(ticks>0 && risk>=0 && risk<=1024 && test.keep>=0 && test.keep<=128);
    assert(!test.inspect || ((env.kind==signal || env.delay<=2) && test.keep==128 && !test.replace));
    assert(!test.pad || test.keep>=1);
    assert(!test.replace || (test.from>=1 && test.from<=test.replace && test.replace<=128));
    z.reset();
    z.tally={};
    ReadingCounts q{};
    auto& w=z.w;
    auto* e=field<std::int16_t>(w.row,kEnergyOffset);
    std::uint64_t id[kCapacity];
    int site[kCapacity],score[kCapacity*kActions],intake[kCapacity],actions[kCapacity],expected[kCapacity];
    std::uint8_t poison[kSites]{};
    for (int t=0;t<ticks && z.live();++t) {
        const auto tick=w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(w.header(),tick);
        ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),4);
        ++q.ticks;
        q.decisions+=z.live();
        const bool audit=test.inspect && tick%19==7;
        for (int j=0;j<kCapacity;++j) {
            site[j]=-1;
            if (!w.alive(j)) continue;
            id[j]=w.ids()[j];
            site[j]=w.positions()[j];
            const bool bad=env.spoiled(site[j],tick,risk);
            poison[site[j]]=bad;
            q.risk+=bad;
            auto& net=z.net[j];
            const auto& h=z.record[j];
            int* dest=score+j*kActions;
            if (test.keep<net.size() || (test.replace && test.replace<=std::min(net.size(),h.age))) {
                int val[128],adj[kActions];
                int x=0;
                if (test.replace && h.age>=test.replace) {
                    x=h.back(test.from);
                    if (test.substitute) x=(counter_rng32(key,0x71d116u,id[j],0,0)&1u)?1:-1;
                }
                h.replay(net,env.bound,val,test.keep,test.replace,x,test.pad);
                net.scores(val,z.env.gain,dest);
                net.scores(net.h.data(),z.env.gain,adj);
                q.altered+=!std::equal(adj,adj+kActions,dest);
            } else net.scores(net.h.data(),z.env.gain,dest);
            int constant=test.constant;
            if constexpr (requires { observer.constant(j); }) {
                // Inherited gains use an individual multiplier. The fixed-gain
                // observer above is intentionally disabled for this pilot.
                assert(!test.inspect && test.constant==32);
                constant=observer.constant(j);
            }
            adjust_constant(w.row,j,constant,dest);
        }
        if (audit) {
            alignas(64) std::uint8_t shadow[kStateBytes];
            std::memcpy(shadow,w.row,kStateBytes);
            for (int i=0;i<kSites;++i)
                (void)update_site(shadow,i,tick,key,memory::mask,nullptr,false);
            for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
                expected[j]=controller_action(shadow,j,memory::mask,key,0,score+j*kActions);
                inspect(z,env,j,shadow,key,score+j*kActions,q,test.constant);
                if constexpr (requires { observer.value(z,j,shadow,key,expected[j],poison[site[j]]); })
                    observer.value(z,j,shadow,key,expected[j],poison[site[j]]);
            }
        }
        // An optional study debits the current occupants only. Its action
        // scores must retain their pre-payment values (checked above and below).
        if constexpr (requires { observer.charge(z,key,score); })
            observer.charge(z,key,score);
        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
            w.events,kEventRowsPerTick,&w.count,1,mutate ? memory::mask : (memory::mask & ~kMutation),
            env.minimum,nullptr,poison,actions,score,intake);
        assert(w.header()[kStatus]==0 && w.header()[kNextAbsoluteTick]==tick+1);
        assert(w.header()[kActiveCount]+w.header()[kDeathCount]==kInitialPopulation+w.header()[kBirthCount]);
        levels::split_fee(z,actions);
        z.by_id.resize(w.header()[kNextAgentId]);
        for (int j=0;j<kCapacity;++j) {
            if (site[j]>=0) {
                if (audit) {
                    assert(expected[j]==actions[j]);
                    if constexpr (requires { observer.realized(j,intake[j]); })
                        observer.realized(j,intake[j]);
                }
                q.gathers+=actions[j]==5;
                if (intake[j]) assert(actions[j]==5 && (intake[j]<0)==bool(poison[site[j]]));
                if (intake[j]>0) { ++q.good; q.earned+=intake[j]; }
                if (intake[j]<0) { ++q.bad; q.lost-=intake[j]; }
                if (w.alive(j) && w.ids()[j]==id[j]) {
                    const int x=env.kind==signal ? env.cue(site[j],tick+32) : int(e[j]);
                    z.net[j].step(x,env.bound);
                    int fee=0;
                    if constexpr (requires { observer.charge(z,key,score); })
                        fee=observer.fee[j];
                    z.record[j].push(x,site[j],intake[j],fee);
                }
            }
            const auto& ev=w.events[kCapacity+j];
            if (ev.event_kind==2) {
                z.arrive(j,ev,key,mutate);
                z.record[j].age=0;
                observer.birth(z,j,ev,key);
                assert(e[j]==30);
            }
        }
        observer.after(z,tick);
    }
    q.census(z,env.kind==signal ? env.delay : env.delay+1);
    return q;
}

struct Nothing {
    void birth(Arena&,int,const LifecycleEventRow&,uint2) {}
    void after(Arena&,std::uint64_t) {}
};
inline ReadingCounts run(Arena& z,const Habitat& h,int t,int r,bool mutate=true,Test test={}) {
    Nothing nil;
    return play(z,h,t,r,mutate,test,nil);
}
}
}
