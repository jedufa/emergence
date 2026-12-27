// An opt-in W32 study. Each survivor receives exactly one level per completed tick.
#pragma once
#include "../level/study.hpp"

namespace {
namespace memory {
using namespace experience;
enum Change { normal, disconnect, mute, duplicate, opposite, without_food, except_food,
              all_flat, disable_delta, preserve_delta, forget_old };
struct Config {
    int bound=127;      // Internal dynamic range, one recovers ternary memory.
    int offset=32;
    int bias=1;
    int readout=1;      // Clipping at one preserves the earlier ternary motor scale.
    int scale=1;
    int wide=n;         // How many of the n units use the higher internal bound?
    int topology=0;
    int binary=0;
    int threshold=1;
    int input(int energy) const { return (energy-offset)/scale; }
    void check() const {
        assert(bound>=1 && bound<=32767 && offset>=0 && offset<=512);
        assert(scale>0 && scale<=32 && readout>0 && readout<=127 && bias>=0 && bias<=32);
        assert(wide>=0 && wide<=n);
        assert(topology>=0 && topology<=7 && binary>=0 && binary<=3);
        assert(threshold>=1 && threshold<=6);
    }
    int weight(int v) const {
        return binary&1 ? (v>0)-(v<0) : v;
    }
    int incoming(const Genes& g,int i,int j) const {
        int a=g.get(rec+i*n+j);
        if (abs(a)<threshold) return 0;
        switch (topology) {
            case 0: break;                                      // unrestricted
            case 1: if (i==j) return 0; break;                  // no self coupling
            case 2: if (i<=j) return 0; break;                  // strictly triangular
            case 3: if (j || i==j) return 0; break;             // fan out from unit zero
            case 4: if (i==j || g.get(n+i)<=0) return 0; break; // gated off-diagonal
            case 5: if (i==j || g.get(n+j)>0 || g.get(n+i)<=0) return 0; break;
            case 6: if ((j+1)%n!=i) return 0; break;           // directed ring
            case 7: if (i==j || g.get(n+i)<=g.get(n+j)) return 0; break;
        }
        return weight(a);
    }
    Hidden next(const Genes& g,const Hidden& old,int energy,Change mode=normal) const {
        Hidden result{};
        const int x=mode==mute ? 0 : input(energy);
        for (int i=0;i<n;++i) {
            int v=x*weight(g.get(i))+bias*g.get(n+i);
            if (mode!=disconnect)
                for (int j=0;j<n;++j) v+=old[j]*incoming(g,i,j);
            const int limit=i<wide ? bound : 1;
            result[i]=clamp_int(v,-limit,limit);
        }
        return result;
    }
    void scores(const Genes& g,Hidden h,int gain,int* dest) const {
        for (int& v:h) v=clamp_int(v,-readout,readout);
        if (!(binary&2)) {
            g.scores(h,gain,dest);
            return;
        }
        for (int k=0;k<kActions;++k) {
            int sum=0;
            for (int j=0;j<n;++j) {
                int v=g.get(out+k*n+j);
                sum+=h[j]*((v>0)-(v<0));
            }
            dest[k]=gain*sum;
        }
    }
};

// An ordered network with at most three units has a finite impulse response
// before clipping. Find channels carrying x(t) - x(t-1), up to a scalar.
using Channels = std::array<bool,n>;
Channels differences(const Config& net,const Genes& g) {
    assert((n==2 || (n==3 && net.topology==7)) && !net.bias);
    Hidden a{},b{},c{};
    for (int i=0;i<n;++i) a[i]=net.weight(g.get(i));
    for (int i=0;i<n;++i)
        for (int j=0;j<n;++j) b[i]+=net.incoming(g,i,j)*a[j];
    Channels delta{};
    for (int i=0;i<n;++i) {
        for (int j=0;j<n;++j) c[i]+=net.incoming(g,i,j)*b[j];
        delta[i]=a[i] && a[i]==-b[i] && !c[i];
        // For an unrestricted two-unit circuit require the whole row of
        // A squared to vanish, even for an arbitrary earlier hidden state.
        if (net.topology!=7) for (int k=0;k<n;++k) {
            int coeff=0;
            for (int j=0;j<n;++j) coeff+=net.incoming(g,i,j)*net.incoming(g,j,k);
            if (coeff) delta[i]=false;
        }
    }
    return delta;
}

// Observer only. The intact controller has no access to this record.
struct History {
    Hidden earlier{},prior{};
    int age{},from{},to{},amount{};
    bool harvest{};
    void save(const Hidden& h,int energy,int intake) {
        earlier=prior;
        prior=h;
        from=to;
        to=energy;
        harvest=intake!=0;
        amount=intake;
        ++age;
    }
    Hidden replay(const Config& net,const Genes& g,int previous,Change op) const {
        return net.next(g,net.next(g,earlier,previous,op),to,op);
    }
};
// Intervention at scoring only. Retry from a blank state with the same
// reading for the full input history (up to n ticks in a ranked circuit).
Hidden flatten(const Config& net,const Agent& a,const History& h,Change op) {
    assert(h.age>=2);
    if (op==forget_old) return net.next(a.g,net.next(a.g,Hidden{},h.from),h.to);
    Hidden same{};
    if (net.topology!=7) {
        assert(op!=all_flat);
        same=h.replay(net,a.g,h.to,normal);
    } else {
        for (int t=0;t<std::min(h.age,n);++t) same=net.next(a.g,same,h.to);
    }
    if (op==all_flat) return same;
    auto delta=differences(net,a.g);
    for (int i=0;i<n;++i)
        if (delta[i]!=(op==disable_delta)) same[i]=a.h[i];
    return same;
}

struct Totals {
    long ticks{},decisions{},risk{},gathers{},risky{},good{},bad{},earned{},lost{},first{};
    long checked{},pairs{},visible{},up{},down{},both{},neither{};
    long steady{},changed{},altered{};
    long matched{},prefer{},avoid{},stable{},absent{},coded{},inexact{};
    void emit(State& z,bool extended=false) const {
        // A missing recipient uses its extinct source for the empty census.
        // Its last nonempty source window may have included births.
        const Counts empty{};
        const auto& m=(!ticks && !z.live()) ? empty : z.m;
        for (long x:{long(z.live()),m.births,m.breeders,m.mutations,ticks,decisions,
                    risk,gathers,risky,good,bad,earned,lost,first,checked,pairs,visible,up,down,
                    both,neither,steady,changed,altered}) std::cout << ',' << x;
        if (extended) for (long x:{matched,prefer,avoid,stable,absent,coded,inexact})
            std::cout << ',' << x;
        std::cout << '\n';
    }
};

inline constexpr auto mask=laws | std::uint64_t(kSymmetricJungle);

struct Run {
    Config net;
    History obs[kCapacity]{};
    Totals q{};
    explicit Run(Config cfg) : net(cfg) { net.check(); }

    // Reconstruct choices at exactly the production action boundary.
    template<class Population>
    void sample(Population& z, int j,const std::uint8_t* row,uint2 key,Change op,int factual) {
        ++q.checked;
        const auto& a=z.agents[j];
        const auto& h=obs[j];
        if (h.age<2 || !h.harvest) return;
        const int d=abs(h.from-h.to);
        if (d && h.to-d>=1 && h.to+d<=32767) {
            ++q.pairs;
            q.visible+=net.input(h.to-d)!=net.input(h.to+d);
            int bits=0;
            for (int k:{0,1}) {
                const int previous=h.to+(k ? -d : d);
                auto after=h.replay(net,a.g,previous,op);
                int extra[kActions];
                net.scores(a.g,after,z.env.gain,extra);
                const int choice=controller_action(row,j,mask & ~kMutation,key,0,extra);
                if (previous==h.from) assert(after==a.h && choice==factual);
                bits|=(choice==5)<<k;
            }
            q.up+=bits==2;
            q.down+=bits==1;
            q.both+=bits==3;
            q.neither+=bits==0;
            if (op==disconnect) assert(bits==0 || bits==3);
        }
        // Keep the metabolic debit of one fixed and vary the sign of the
        // actual amount harvested. Exclude cap truncation and non-gains.
        const int take=abs(h.amount);
        if (take<=1 || h.from+h.amount-1!=h.to ||
            h.to+1-take<1 || h.to+1+take>32767) return;
        ++q.matched;
        unsigned outcome=0;
        for (int k:{0,1}) {
            int from=h.to+1+(k ? -take : take);
            auto next=h.replay(net,a.g,from,op);
            int adj[kActions];
            net.scores(a.g,next,z.env.gain,adj);
            int choice=controller_action(row,j,mask & ~kMutation,key,0,adj);
            if (from==h.from) assert(next==a.h && choice==factual);
            outcome|=unsigned(choice==5)<<k;
        }
        if constexpr (requires { z.inspect(net,j,row,key,h,outcome); }) {
            if (op==normal) z.inspect(net,j,row,key,h,outcome);
        }
        q.prefer+=outcome==2;
        q.avoid+=outcome==1;
        q.stable+=outcome==3;
        q.absent+=outcome==0;
        if (op==disconnect) assert(outcome==0 || outcome==3);
        if ((n==2 || (net.topology==7 && n==3)) && op==normal && !net.bias) {
            const auto delta=differences(net,a.g);
            for (int i=0;i<n;++i) if (delta[i]) {
                ++q.coded;
                q.inexact+=a.h[i]!=net.weight(a.g.get(i))*(net.input(h.to)-net.input(h.from));
            }
        }
    }

    // A population can observe the inheritance event while retaining the
    // same state, scoring and transition code. Standard callers use State.
    template<class Population>
    void play(Population& z,const WorldRisk& env,int steps,int risk,int mutation,
              int minimum,Change op=normal,bool observe=false) {
        assert(steps>0 && risk>=0 && risk<=1024 && minimum>=31 && minimum<=100);
        assert(mutation>=0 && mutation<=1024);
        assert(!observe || (!mutation && (op==normal || op==disconnect)));
        const bool rewrite=op==duplicate || op==opposite || op==without_food || op==except_food;
        const bool flattening=op==forget_old || op==all_flat || op==disable_delta || op==preserve_delta;
        const bool trace=observe || rewrite || flattening;
        z.reset();
        q={};
        auto& w=z.w;
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto births=w.header()[kBirthCount];
        int old[kCapacity],site[kCapacity],actions[kCapacity],intake[kCapacity];
        int score[kCapacity*kActions];
        std::uint8_t spoiled[kSites]{};
        std::uint64_t id[kCapacity];
        bool fed[kCapacity]{};
        for (int k=0;k<steps && z.live();++k) {
            auto tick=w.header()[kNextAbsoluteTick];
            ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),4);
            const auto key=rng_tick_key(w.header(),tick);
            ++q.ticks;
            q.decisions+=z.live();
            for (int j=0;j<kCapacity;++j) {
                site[j]=-1;
                if (!w.alive(j)) continue;
                id[j]=w.ids()[j];
                old[j]=e[j];
                site[j]=w.positions()[j];
                spoiled[site[j]]=env.bad(site[j],tick,risk);
                q.risk+=spoiled[site[j]];
                const auto& a=z.agents[j];
                Hidden read=a.h;
                if (trace && obs[j].age>=2) {
                    const auto& h=obs[j];
                    assert(h.to==e[j] && h.replay(net,a.g,h.from,op)==a.h);
                    if (flattening) {
                        read=flatten(net,a,h,op);
                        q.altered+=read!=a.h;
                    }
                    if (rewrite && !(op==without_food && !h.harvest) && !(op==except_food && h.harvest)) {
                        int value=op==opposite ? clamp_int(2*h.to-h.from,1,32767) : h.to;
                        read=h.replay(net,a.g,value,op);
                        q.altered+=read!=a.h;
                    }
                }
                net.scores(a.g,read,z.env.gain,score+j*kActions);
            }
            const bool check=observe && tick%19==7;
            int expected[kCapacity];
            if (check) {
                alignas(64) std::uint8_t shadow[kStateBytes];
                std::memcpy(shadow,w.row,kStateBytes);
                for (int i=0;i<kSites;++i)
                    (void)update_site(shadow,i,tick,key,mask & ~kMutation,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
                    expected[j]=controller_action(shadow,j,mask & ~kMutation,key,0,score+j*kActions);
                    sample(z,j,shadow,key,op,expected[j]);
                }
            }
            advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
                w.events,kEventRowsPerTick,&w.count,1,mutation ? mask : (mask & ~kMutation),
                minimum,nullptr,spoiled,actions,score,intake);
            assert(w.header()[kStatus]==0 && w.header()[kNextAbsoluteTick]==tick+1);
            assert(w.header()[kActiveCount]+w.header()[kDeathCount]==kInitialPopulation+w.header()[kBirthCount]);
            levels::split_fee(z,actions);
            z.by_id.resize(w.header()[kNextAgentId]);
            for (int j=0;j<kCapacity;++j) {
                if (site[j]>=0) {
                    if (check) assert(actions[j]==expected[j]);
                    if (actions[j]==5) {
                        ++q.gathers;
                        q.risky+=spoiled[site[j]];
                    }
                    if (intake[j]) assert(actions[j]==5 && (intake[j]<0)==bool(spoiled[site[j]]));
                    if (intake[j]>0) { ++q.good; q.earned+=intake[j]; }
                    if (intake[j]<0) { ++q.bad; q.lost-=intake[j]; }
                    if (w.alive(j) && w.ids()[j]==id[j]) {
                        if (intake[j]>0 && e[j]>old[j]) fed[j]=true;
                        auto& a=z.agents[j];
                        if (trace) obs[j].save(a.h,e[j],intake[j]);
                        // Only the ending level goes into the controller.
                        auto next=net.next(a.g,a.h,e[j],op);
                        q.steady+=next==a.h;
                        q.changed+=next!=a.h;
                        a.h=next;
                    }
                }
                const auto& ev=w.events[kCapacity+j];
                if (ev.event_kind==2) {
                    for (auto uid:{ev.parent_a_id,ev.parent_b_id}) {
                        const int p=z.by_id.at(uid);
                        if (!z.agents[p].born || z.agents[p].bred) continue;
                        assert(fed[p] && e[p]+15>=minimum);
                        ++q.first;
                    }
                    z.birth(j,ev,key,mutation);
                    fed[j]=false;
                    if (trace) obs[j]={};
                    assert(z.agents[j].h==Hidden{} && e[j]==30);
                }
            }
        }
        assert(q.first==z.m.breeders && z.m.births==long(w.header()[kBirthCount]-births));
    }
};
}  // namespace memory
}  // namespace
