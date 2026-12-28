// Independent full-lifetime CPU oracle for the recurrence experiment.
// The regression suite uses archived founder 3957669562 only. The wrapper
// renames existing executable entries exclusively in a disposable tree.
#include "experiment.cpp"
#include <map>
#include <string>

#ifdef NDEBUG
#error "Regression checks require assertions"
#endif
namespace recurrence_check {
using namespace draw;
using Vec=std::array<int,6>;
using Vote=std::array<int,7>;
using History=std::vector<int>;
static_assert(kActions==7 && kCapacity==512);
std::map<std::string,long> coverage;
constexpr unsigned old_seed=3957669562u;
std::uint64_t state=0x5df73d59fcd0fe0cULL;
unsigned sample(unsigned width) {
    state=state*6364136223846793005ULL+1442695040888963407ULL;
    return unsigned(state>>32)%width;
}
int direction(int x) { return x<0 ? -1 : (x>0 ? 1 : 0); }
constexpr int offset(int i) { return i*i+9*i; }
int physical(const Pair& g,int i,int local) {
    int value=0;
    for (const auto& strand:g.copy)
        if (i<strand.size) value+=strand.bases.at(offset(i)+local);
    return value;
}
int choose(Vote native,const Vote& added) {
    for (int k=0;k<7;++k) native[k]+=added[k];
    return int(std::max_element(native.begin(),native.end())-native.begin());
}

// All previous states come from dense chronological execution, independent
// of Trace::remember, Trace::pre, Trace::replay and the sparse circuit.
struct Dense {
    int width{};
    bool loop{};
    Vec energy{},self{};
    Vec links[6]{};
    Vote motor_weights[6]{};
    Dense()=default;
    Dense(const Pair& g,bool active):width(g.size()) {
        assert(width<=6);
        for (int i=0;i<width;++i) {
            energy[i]=direction(physical(g,i,0));
            self[i]=active ? direction(physical(g,i,9+2*i)) : 0;
            loop|=self[i]!=0;
            for (int j=0;j<i;++j) links[i][j]=direction(physical(g,i,9+2*j));
            for (int k=0;k<7;++k) motor_weights[i][k]=physical(g,i,2+k);
        }
    }
    int depth() const {
        Vec d{};
        int answer=0;
        for (int i=0;i<width;++i) {
            d[i]=energy[i]!=0;
            for (int j=0;j<i;++j) if (links[i][j] && d[j]) d[i]=std::max(d[i],d[j]+1);
            for (int k=1;k<7;++k)
                if (motor_weights[i][k]!=motor_weights[i][0]) answer=std::max(answer,d[i]);
        }
        return answer;
    }
    Vec update(const Vec& old,int x,int bound=1023,bool remove=false) const {
        Vec next{};
        for (int i=0;i<width;++i) {
            int v=energy[i]*x;
            if (!remove) v+=self[i]*old[i];
            for (int j=0;j<width;++j) v+=old[j]*links[i][j];
            next[i]=std::max(-bound,std::min(bound,v));
        }
        return next;
    }
    // Regimes 1 and 2 alter a single sample in the entire observed lifetime.
    // Regime 3 deliberately discards the prefix. Regime 4 removes the loop
    // and still replays the *whole* lifetime as an independent control.
    Vec from_birth(const History& h,int branch,int bound=1023) const {
        const int age=int(h.size());
        const int lag=branch==1 ? 3 : branch==2 ? 7 : 0;
        const int start=branch==3 ? std::max(0,age-6) : 0;
        Vec v{};
        for (int p=start;p<age;++p) {
            const int x=(lag && p==age-lag) ? h[p+1] : h[p];
            v=update(v,x,bound,branch==4);
        }
        return v;
    }
    Vote scores(const Vec& hidden) const {
        Vote out{};
        for (int k=0;k<7;++k) for (int i=0;i<width;++i)
            out[k]+=96*motor_weights[i][k]*direction(hidden[i]);
        return out;
    }
};

Vec replay(const growth::Trace& tr,const Circuit& net,int branch,int bound=1023) {
    const int lag=branch==1 ? 3 : branch==2 ? 7 : 0;
    const int replacement=lag && tr.age>=lag ? tr.back(lag-1) : 0;
    Vec result{};
    tr.replay(net,bound,result.data(),128,lag,replacement,false,branch>=3 ? branch-2 : 0);
    return result;
}

void one_row() {
    // All three histories have the same last seven readings. The eighth
    // controls the prefix of this one-row negative feedback unit. For 11,
    // a lag-seven substitution flips the winning action at identical native
    // margins. Six-step reset and feedforward scoring give other values.
    diagonal::enabled=true;
    Pair g;
    g.reset(1);
    auto& a=g.copy[0].bases;
    a[0]=1; a[9]=-1; a[2]=-1; a[7]=1;
    for (int prefix:{9,11,13}) {
        Circuit net;
        net.express(g,false);
        growth::Trace tr;
        for (int x:{prefix,12,10,10,10,10,10,10}) {
            tr.remember(net); net.step(x,1023); tr.push(x);
        }
        const Vec a0=replay(tr,net,0), a7=replay(tr,net,2), reset=replay(tr,net,3), off=replay(tr,net,4);
        assert(a0[0]==12-prefix && a7[0]==10-prefix && reset[0]==0 && off[0]==10);
        if (prefix==11) {
            const Dense expected(g,true);
            assert(choose({},expected.scores(a0))==5 && choose({},expected.scores(a7))==0);
        }
        ++coverage["same_recent_history_examples"];
    }

    // The pre-recurrence observer required equal decisions whenever width
    // was smaller than its probe lag. Trigger a real lag-three sign probe
    // on a one-row circuit. Native weights are zero to isolate the choice.
    auto z=create(old_seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    z->genes[0]=g;
    auto& net=z->net[0];
    net.express(g,false);
    auto& tr=z->record[0];
    auto* policy=field<std::int32_t>(z->w.row,kExpressedPolicyOffset);
    for (int k=0;k<7;++k) for (int group=0;group<4;++group)
        policy[expressed_policy_index(k,group,0)]=0;
    for (int x:{11,10,13,13}) {
        net.step(x,1023);
        tr.push(x,z->w.positions()[0],tr.age==2 ? 4 : 0);
    }
    // Reconstruct the four prior states directly, independently of remember.
    tr.stored[0][0]=0; tr.stored[1][0]=11; tr.stored[2][0]=-1; tr.stored[3][0]=14;
    assert(net.h[0]==-1 && tr.back(3)==10);
    ReadingCounts counts;
    const Habitat env(old_seed,interleaved,2,limit,60);
    Vote original=Dense(g,true).scores({-1});
    growth::inspect(*z,env,0,z->w.row,uint2{1,1},original.data(),counts);
    assert(counts.probes==1 && counts.weak==1 && counts.different==1);
    // The same check with the loop disabled remains insensitive.
    diagonal::enabled=false;
    net.express(g,false);
    for (int x:{11,10,13,13}) net.step(x,1023);
    original=Dense(g,false).scores({13});
    growth::inspect(*z,env,0,z->w.row,uint2{1,1},original.data(),counts);
    assert(counts.probes==2 && counts.weak==2 && counts.different==1);
}

void histories() {
    for (bool enabled:{false,true}) {
        diagonal::enabled=enabled;
        for (int a=0;a<=6;++a) for (int b=0;b<=6;++b) for (int bound:{1,1023}) {
            Pair g; g.copy[0].reset(a); g.copy[1].reset(b);
            for (auto& side:g.copy) for (auto& q:side.bases) q=Allele(int(sample(7))-3);
            Dense oracle(g,enabled);
            Circuit net;
            net.express(g,false);
            assert(net.depth()==oracle.depth());
            growth::Trace tr;
            tr.value.fill(32767);
            for (auto& v:tr.stored) v.fill(-777);
            History h;
            std::vector<Vec> prefix;
            Vec direct{};
            for (int age=0;age<=143;++age) {
                if (age) {
                    const int x=age%19==0 ? 32767 : int(sample(140))+1;
                    h.push_back(x);
                    prefix.push_back(direct);
                    tr.remember(net);
                    net.step(x,bound);
                    tr.push(x);
                    direct=oracle.update(direct,x,bound);
                }
                assert(std::equal(net.h.begin(),net.h.end(),direct.begin()));
                for (int lag=1;lag<=std::min(7,age);++lag) {
                    assert(tr.back(lag)==h[age-lag]);
                    assert(std::equal(tr.pre(lag),tr.pre(lag)+net.size(),prefix[age-lag].begin()));
                }
                for (int branch=0;branch<5;++branch) {
                    const auto actual=replay(tr,net,branch,bound);
                    assert(actual==oracle.from_birth(h,branch,bound));
                    Vote v{};
                    net.scores(actual.data(),96,v.data());
                    assert(v==oracle.scores(actual));
                    if (!branch || (!oracle.loop && branch>=2)) assert(actual==direct);
                    if (branch==2 && !oracle.loop && age>=7)
                        ++coverage["synthetic_no_loop_controls"];
                    if (branch==2 && actual!=direct) ++coverage["synthetic_lag7_changes"];
                    ++coverage["synthetic_replays"];
                    if (age>=128) ++coverage["energy_ring_boundary_replays"];
                }
            }
            ++coverage["synthetic_networks"];
        }
    }
}

// Exhaust all diagonal allele pairs, source indices, growth sides and
// widths. Slot 2 is a synthetic newborn reused without a world tick.
void newborns(const std::string& path) {
    auto z=create(old_seed,bare,true,false,Rule{0,6,24,0,0,false,false,0});
    z->reset();
    auto w=std::make_unique<Loop>(path);
    w->mode=1;
    auto* e=field<std::int16_t>(z->w.row,kEnergyOffset);
    for (int p:{0,1}) { gate::action[p]=0; gate::ready[p]=60; e[p]=45; }
    e[2]=30;
    z->w.header()[kNextAbsoluteTick]=1;
    LifecycleEventRow event{};
    event.parent_a_id=z->w.ids()[0]; event.parent_b_id=z->w.ids()[1];
    event.agent_id=z->w.ids()[2]; event.event_kind=2;
    for (bool enabled:{false,true}) for (int side:{0,1}) for (int n=1;n<6;++n)
    for (int src=0;src<n;++src) {
        diagonal::enabled=enabled;
        uint2 key{0,91835};
        for (;;) {
            ++key.x;
            assert(key.x<100000u);
            const auto v=counter_rng4x32(key,0x71d101u,event.agent_id,side,0);
            const auto other=counter_rng4x32(key,0x71d101u,event.agent_id,1-side,0);
            if ((v.x&1023u)<24 && int((std::uint64_t(v.y)*unsigned(n))>>32)==src &&
                (other.x&1023u)>=24) break;
        }
        for (int x=-3;x<=3;++x) for (int y=-3;y<=3;++y) {
            for (int p:{0,1}) {
                auto& g=z->genes[p];
                g.reset(n);
                for (auto& strand:g.copy) {
                    strand.bases[offset(src)]=1;
                    strand.bases[offset(src)+9+2*src]=Allele(p ? y : x);
                    if (src) strand.bases[offset(src)+9]=-1;
                    strand.bases[0]=1;
                }
            }
            z->arrive(2,event,key,true);
            w->birth(*z,2,event,key);
            auto& net=z->net[2];
            const int expected=enabled ? direction(x+y) : 0;
            assert(net.size()==n+1 && w->family[2].twin==src);
            assert(z->genes[2].copy[side].read(offset(n)+9+2*n)==expected);
            assert(net.units[n].self==expected && net.units[src].self==expected);
            for (int input:{1,2,30,7,32767,1,21,2,8,90,7}) {
                net.step(input,1023);
                assert(net.h[src]==net.h[n]);
            }
            ++coverage["synthetic_births"];
            if (expected<0) ++coverage["synthetic_negative_copies"];
            if (expected>0) ++coverage["synthetic_positive_copies"];
        }
    }
}

// Decode the native features directly from the actual shadow state. This
// separately checks the captured native margins, including first-maximum ties.
Vote native_scores(const std::uint8_t* sites,int j) {
    auto position=field<std::uint16_t>(sites,kPositionOffset)[j];
    const int north=(position+992)%1024;
    const int east=position/32*32+(position+1)%32;
    const auto* occupancy=field<std::uint16_t>(sites,kOccupancyOffset);
    const int resource=field<std::uint16_t>(sites,kResourceOffset)[position];
    const int impact=field<std::uint16_t>(sites,kEedImpactOffset)[position];
    const int terrain=field<std::uint8_t>(sites,kTerrainOffset)[position];
    int features[16]={
        32,field<std::int16_t>(sites,kEnergyOffset)[j]/8-16,
        field<std::int16_t>(sites,kHealthOffset)[j]/4-16,
        resource/4-16,field<std::uint8_t>(sites,kWdlActiveOffset)[position]*8-16,
        int(field<std::uint8_t>(sites,kJungleOffset)[position])-16,impact/4-16,
        field<std::uint16_t>(sites,kEedPendingOffset)[position]/4-16,
        field<std::uint16_t>(sites,kScentOffset)[position]/4-16,
        field<std::uint16_t>(sites,kWasteOffset)[position]/4-16,
        field<std::uint16_t>(sites,kAgeOffset)[j]/8-16,
        occupancy[north]==kEmpty ? 16 : -16, occupancy[east]==kEmpty ? 16 : -16,
        (field<std::uint64_t>(sites,kAgentIdOffset)[j]&1) ? 16 : -16,
        (field<std::uint64_t>(sites,kHeaderOffset)[kNextAbsoluteTick]&1) ? 16 : -16,
        resource-impact-8*terrain};
    const auto* policy=field<std::int32_t>(sites,kExpressedPolicyOffset);
    Vote out{};
    for (int k=0;k<7;++k) for (int f=0;f<16;++f) {
        const auto group=std::uint32_t(policy[expressed_policy_index(k,f/4,j)]);
        const int byte=int((group>>(8*(f%4)))&255u);
        out[k]+=(byte>=128 ? byte-256 : byte)*std::clamp(features[f],-127,127);
    }
    return out;
}

struct Life {
    Dense d;
    History h;
    std::vector<Vec> before;
    Vec state{};
    void push(int e) {
        before.push_back(state);
        h.push_back(e);
        state=d.update(state,e);
    }
};
struct Live : Loop {
    using Loop::Loop;
    std::array<Life,kCapacity> life{};
    std::array<std::uint64_t,kCapacity> occupant{};
    std::array<int,kCapacity> expected{};
    int branch{};
    long scores_checked{},updates{},live_births{},eligible_additions{},written{},frozen_births{};
    long altered{},live_hidden{},live_scores{},live_actions{},live_no_loop{},reuses{},capture{};
    long ages{},tested{},rest_gather{};
    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        Loop::value(z,j,sites,key,action,bad);
        const auto& l=life[j];
        const auto native=native_scores(sites,j);
        assert(std::equal(native.begin(),native.end(),score_capture));
        const auto old=l.d.scores(l.state);
        assert(choose(native,old)==action);
        ++capture;
        if (l.h.size()<7) return;
        ++ages;
        if (l.h[l.h.size()-7]==l.h[l.h.size()-6]) return;
        ++tested;
        const auto alt=l.d.from_birth(l.h,2);
        const auto vote=l.d.scores(alt);
        if (!l.d.loop) { ++live_no_loop; assert(l.state==alt); }
        live_hidden+=l.state!=alt;
        live_scores+=old!=vote;
        const int alt_action=choose(native,vote);
        if (alt_action!=action && !live_actions)
            assert(first==long(field<std::uint64_t>(sites,kHeaderOffset)[kNextAbsoluteTick]+1) && !example.empty());
        live_actions+=alt_action!=action;
        rest_gather+=(action==0 && alt_action==5) || (action==5 && alt_action==0);
        assert(live_hidden==before_delta && live_scores==score_delta && live_actions==action_delta);
        assert(no_loop_probes==live_no_loop);
    }
    void charge(Arena& z,uint2 key,int* adj) {
        alignas(64) std::uint8_t sites[kStateBytes];
        if (frozen) {
            std::memcpy(sites,z.w.row,kStateBytes);
            for (int i=0;i<kSites;++i) (void)update_site(sites,i,z.w.header()[kNextAbsoluteTick],
                                                        key,memory::mask,nullptr,false);
        }
        for (int j=0;j<kCapacity;++j) {
            if (!z.w.alive(j)) { expected[j]=-1; continue; }
            occupant[j]=z.w.ids()[j];
            const auto& l=life[j];
            const auto hidden=branch ? l.d.from_birth(l.h,branch) : l.state;
            const auto v=l.d.scores(hidden);
            assert(std::equal(v.begin(),v.end(),adj+7*j));
            if (frozen) {
                expected[j]=choose(native_scores(sites,j),v);
                altered+=v!=l.d.scores(l.state);
            }
            ++scores_checked;
        }
        Loop::charge(z,key,adj);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        int target=-1,expected_self=0;
        for (int a:{0,1}) {
            const int parent=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const auto& donor=z.genes[parent].copy[(bits>>a)&1u];
            const int n=donor.size;
            const auto& child=z.genes[j];
            if (frozen) {
                assert(child.copy[a].bases==donor.bases && child.copy[a].size==n);
            } else if (n>0 && child.copy[a].size==n+1 && child.copy[1-a].size<=n) {
                assert(!physical(child,n,9+2*n));
                const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
                const int src=int((std::uint64_t(draw.y)*unsigned(n))>>32);
                expected_self=diagonal::enabled ? direction(physical(child,src,9+2*src)) : 0;
                target=n;
                ++eligible_additions;
                written+=expected_self!=0;
            }
        }
        Loop::birth(z,j,e,key);
        if (target>=0) assert(physical(z.genes[j],target,9+2*target)==expected_self);
        auto& l=life[j];
        reuses+=!l.h.empty();
        l=Life{};
        l.d=Dense(z.genes[j],diagonal::enabled);
        assert(z.record[j].age==0 && z.net[j].depth()==l.d.depth());
        for (int v:z.net[j].h) assert(!v);
        ++live_births;
        frozen_births+=frozen;
    }
    void after(Arena& z,std::uint64_t tick) {
        auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        for (int j=0;j<kCapacity;++j) {
            if (frozen && expected[j]>=0) assert(gate::action[j]==expected[j]);
            if (!z.w.alive(j) || z.w.ids()[j]!=occupant[j]) continue;
            auto& l=life[j];
            l.push(energy[j]);
            const auto& actual=z.record[j];
            assert(int(l.h.size())==actual.age);
            for (int lag=1;lag<=std::min(actual.age,7);++lag) {
                assert(actual.back(lag)==l.h[actual.age-lag]);
                const auto& pre=l.before[actual.age-lag];
                assert(std::equal(actual.pre(lag),actual.pre(lag)+l.d.width,pre.begin()));
            }
            assert(std::equal(z.net[j].h.begin(),z.net[j].h.end(),l.state.begin()));
            ++updates;
        }
        Loop::after(z,tick);
    }
};

void real_ticks(const std::string& path,bool enabled) {
    diagonal::enabled=enabled;
    diagonal::regime=0;
    gate::stats={};
    gate::duration=2400;
    auto z=create(old_seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,old_seed,true);
    const Habitat env(old_seed,interleaved,2,limit,60);
    auto w=std::make_unique<Live>(path);
    w->mode=1;
    w->pool=true;
    Test inspect;
    inspect.inspect=true;
    for (int block=0;block<4;++block) {
        w->q={};
        const auto c=play(*z,env,2400,144,true,inspect,*w);
        if (!enabled && block<2) assert(c.active==(block ? 512 : 493));
        coverage["development_ticks"]+=c.ticks;
        assert(c.checks==w->q.audited);
        assert(w->live_births==long(z->w.header()[kBirthCount]));
    }
    assert(w->closed && w->eligible_additions==w->eligible && w->written==w->diagonals);
    assert(w->capture==w->checks && w->live_actions==w->action_delta);
    assert(w->ages==w->observations && w->tested==w->older && w->rest_gather==w->gather_rest);
    assert(!w->late && !w->late_actions && (w->first>0)==(w->live_actions>0));
    if (!enabled) assert(!w->live_hidden && !w->live_actions);
    coverage["development_births"]+=w->live_births;
    coverage["eligible_growths"]+=w->eligible_additions;
    coverage["nonzero_diagonal_copies"]+=w->written;
    coverage["live_score_vectors"]+=w->scores_checked;
    coverage["live_state_updates"]+=w->updates;
    coverage["reused_slots_with_prior_history"]+=w->reuses;
    coverage["native_vote_checks"]+=w->capture;
    coverage["live_lag7_no_loop_controls"]+=w->live_no_loop;
    coverage["live_lag7_hidden_changes"]+=w->live_hidden;
    coverage["live_lag7_score_changes"]+=w->live_scores;
    coverage["live_lag7_action_changes"]+=w->live_actions;
    for (int branch=0;branch<5;++branch) {
        auto clone=std::make_unique<Arena>(*z);
        auto audit=std::make_unique<Live>(*w);
        audit->frozen=true;
        audit->pool=false;
        audit->q={};
        audit->branch=branch;
        diagonal::regime=branch>=3 ? branch-2 : 0;
        Test t;
        if (branch==1) { t.replace=3; t.from=2; }
        if (branch==2) { t.replace=7; t.from=6; }
        const auto c=play(*clone,env,128,384,false,t,*audit);
        assert(c.altered==audit->altered && c.decisions==audit->scores_checked-w->scores_checked);
        assert(c.births==audit->frozen_births && !c.changes.point_changes);
        coverage["frozen_births"]+=c.births;
        coverage["continuation_ticks"]+=c.ticks;
        coverage["challenge_winners"]+=c.decisions;
        coverage["live_score_vectors"]+=c.decisions;
        coverage["live_state_updates"]+=audit->updates-w->updates;
        coverage["altered_score_vectors"]+=c.altered;
        if (!enabled && branch>=2) assert(!c.altered);
    }
}
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    using namespace recurrence_check;
    one_row();
    histories();
    newborns(std::string(argv[1])+"-fixture");
    real_ticks(std::string(argv[1])+"-off",false);
    real_ticks(std::string(argv[1])+"-on",true);
    for (const auto& [key,v]:coverage) std::cout<<key<<' '<<v<<'\n';
    return std::cout.flush() ? 0 : 1;
}
