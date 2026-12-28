// Independent CPU regression checks for the auxiliary sensory experiment.
// stress.py renames the executable entry points only in a disposable tree.
#include "experiment.cpp"
#include <map>
#include <string>

#ifdef NDEBUG
#error "Regression checks require assertions"
#endif
namespace sensory_check {
using namespace draw;
using Vec=std::array<int,6>;
using Vote=std::array<int,7>;
using Slots=std::array<int,kCapacity>;
static_assert(kActions==7 && kCapacity==512);
std::map<std::string,long> coverage;
std::uint64_t state=0x5df73d59fcd0fe0cULL;
unsigned sample(unsigned width) {
    state=state*6364136223846793005ULL+1442695040888963407ULL;
    return unsigned(state>>32)%width;
}
int sign_of(int x) { return x<0 ? -1 : (x>0 ? 1 : 0); }
constexpr int offset(int i) { return i*i+9*i; }
int physical(const Pair& g,int i,int local) {
    int value=0;
    for (const auto& strand:g.copy)
        if (i<strand.size) value+=strand.bases.at(offset(i)+local);
    return value;
}

// Reference implementation uses pre-tick occupancy and a vector of signs.
// The simulator independently indexes partners in a vector of slot numbers.
Slots observations(const int* before,const int* action,const int* intake,uint2 key,int law) {
    Slots v{};
    std::vector<int> signs;
    for (int j=0;j<kCapacity;++j) if (before[j]>=0 && intake[j])
        signs.push_back(sign_of(intake[j]));
    if (law==4 && signs.size()>=2) {
        const auto random=counter_rng32(key,0x71d38au,0,0,0);
        const auto distance=1+((std::uint64_t(random)*(signs.size()-1))>>32);
        std::rotate(signs.begin(),signs.begin()+distance,signs.end());
    }
    auto next=signs.begin();
    for (int j=0;j<kCapacity;++j) if (before[j]>=0) {
        switch (law) {
            case 0: break;
            case 1: v[j]=int(action[j]!=0); break;
            case 2: v[j]=std::abs(intake[j]); break;
            case 3: v[j]=intake[j]; break;
            case 4: if (intake[j]) v[j]=*next++*std::abs(intake[j]); break;
            default: std::abort();
        }
    }
    if (law==4) assert(next==signs.end());
    return v;
}

void reset(int law) {
    extra::law=law;
    extra::cut=0;
    std::fill_n(extra::observed,kCapacity,0);
    extra::nonempty=extra::changed=extra::singletons=extra::eligible_ticks=0;
}

void permutations() {
    for (int law=0;law<=4;++law) {
        reset(law);
        long total=0,single=0,eligible=0,changed=0;
        for (int n=0;n<=kCapacity;++n) for (int pattern=0;pattern<3;++pattern) {
            Slots site{},actions{},intake{};
            const uint2 key{unsigned(n+1),unsigned(89111+pattern)};
            for (int i=0;i<kCapacity;++i) {
                const int j=(269*i+19*pattern)%kCapacity;
                if (i<n) {
                    site[j]=j;
                    actions[j]=5;
                    const int s=pattern==0 ? 1 : pattern==1 ? -1 : (i%3 ? 1 : -1);
                    intake[j]=s*(1+i%7);
                } else if (i%2) {
                    // Poison inactive slots. They cannot enter the rotation.
                    site[j]=-1;
                    actions[j]=5;
                    intake[j]=-9;
                } else {
                    site[j]=j;
                    actions[j]=(i/2)%7;
                }
            }
            const auto expected=observations(site.data(),actions.data(),intake.data(),key,law);
            extra::observe(site.data(),actions.data(),intake.data(),key);
            int balance=0;
            for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
                assert(expected[j]==extra::observed[j]);
                if (law==4) {
                    const int y=extra::observed[j];
                    assert(std::abs(y)==std::abs(intake[j]));
                    if (n<=1) assert(y==intake[j]);
                    balance+=sign_of(y)-sign_of(intake[j]);
                    changed+=y!=intake[j];
                }
            }
            assert(balance==0);
            if (law) { total+=n; single+=n==1; eligible+=n>=2; }
            assert(total==extra::nonempty && single==extra::singletons);
            assert(changed==extra::changed && eligible==extra::eligible_ticks);
            ++coverage["synthetic_observation_cases"];
        }
        if (law==4) coverage["synthetic_shuffled_sign_changes"]=changed;
    }
}

struct Readings {
    Vec energy{},aux{};
    int age{};
    void push(int e,int x) {
        for (int i=5;i>=1;--i) { energy[i]=energy[i-1]; aux[i]=aux[i-1]; }
        energy[0]=e; aux[0]=x;
        ++age;
    }
};

struct Dense {
    int width{};
    Vec energy{},aux{};
    Vec links[6]{};
    Vote motor_weights[6]{};
    Dense()=default;
    Dense(const Pair& g,int law):width(g.size()) {
        assert(width<=6);
        for (int i=0;i<width;++i) {
            energy[i]=sign_of(physical(g,i,0));
            aux[i]=law ? sign_of(physical(g,i,1)) : 0;
            for (int j=0;j<i;++j) links[i][j]=sign_of(physical(g,i,9+2*j));
            for (int k=0;k<7;++k) motor_weights[i][k]=physical(g,i,2+k);
        }
    }
    int depth() const {
        Vec d{};
        int answer=0;
        for (int i=0;i<width;++i) {
            d[i]=energy[i]!=0 || aux[i]!=0;
            for (int j=0;j<i;++j) if (links[i][j] && d[j]) d[i]=std::max(d[i],d[j]+1);
            for (int k=1;k<7;++k)
                if (motor_weights[i][k]!=motor_weights[i][0]) answer=std::max(answer,d[i]);
        }
        return answer;
    }
    Vec update(const Vec& old,int e,int x,int bound) const {
        Vec next{};
        for (int i=0;i<width;++i) {
            int v=energy[i]*e+aux[i]*x;
            for (int j=0;j<width;++j) v+=old[j]*links[i][j];
            next[i]=std::max(-bound,std::min(bound,v));
        }
        return next;
    }
    // Branch indices are 0 factual, 1 third energy, 2 silent, 3 second extra.
    Vec replay(const Readings& h,int branch,int bound) const {
        Readings modified=h;
        if (branch==1 && h.age>=3) modified.energy[2]=h.energy[1];
        if (branch==2) modified.aux.fill(0);
        if (branch==3 && h.age>=2) modified.aux[1]=h.aux[0];
        Vec v{};
        for (int i=std::min(h.age,6)-1;i>=0;--i)
            v=update(v,modified.energy[i],modified.aux[i],bound);
        return v;
    }
    Vote scores(const Vec& hidden) const {
        Vote out{};
        for (int k=0;k<7;++k) for (int i=0;i<width;++i)
            out[k]+=96*motor_weights[i][k]*sign_of(hidden[i]);
        return out;
    }
};

void synthetic_history() {
    for (int law=0;law<=4;++law) {
        reset(law);
        for (int a=0;a<=6;++a) for (int b=0;b<=6;++b) for (int bound:{1,1023}) {
            Pair g;
            g.copy[0].reset(a); g.copy[1].reset(b);
            for (auto& side:g.copy) for (auto& q:side.bases) q=Allele(int(sample(7))-3);
            Dense oracle(g,law);
            Circuit net;
            net.express(g,false);
            assert(net.depth()==oracle.depth());
            growth::Trace trace;
            // Deliberately retain old backing storage when resetting age.
            trace.value.fill(32767); trace.auxiliary.fill(-99);
            Vec direct{};
            Readings history;
            for (int age=0;age<=143;++age) {
                if (age) {
                    const int e=age%19==0 ? 32767 : int(sample(140))+1;
                    const int x=int(sample(15))-7;
                    trace.push(e,1,0,0,x);
                    net.step(e,bound,x);
                    direct=oracle.update(direct,e,x,bound);
                    history.push(e,x);
                }
                assert(std::equal(net.h.begin(),net.h.end(),direct.begin()));
                for (int branch=0;branch<4;++branch) {
                    const int change=branch==1 && age>=3 ? 3 : 0;
                    const int replacement=change ? history.energy[1] : 0;
                    const int cut=branch>=2 ? branch-1 : 0;
                    Vec h{};
                    trace.replay(net,bound,h.data(),128,change,replacement,false,cut);
                    assert(h==oracle.replay(history,branch,bound));
                    Vote v{};
                    net.scores(h.data(),96,v.data());
                    assert(v==oracle.scores(h));
                    if (!branch || !law && branch>=2) assert(h==direct);
                    ++coverage["synthetic_replays"];
                    if (age>=128) ++coverage["ring_boundary_replays"];
                }
            }
            ++coverage["synthetic_networks"];
        }
    }
}

// Read the action and harvest actually recorded by the host observer.
// Compute every score independently before the fee, and every next hidden
// state from the balances and harvests after native outcomes.
struct Live : Sense {
    using Sense::Sense;
    Slots site{};
    std::array<std::uint64_t,kCapacity> before{};
    Readings histories[kCapacity]{};
    Dense controllers[kCapacity]{};
    uint2 tick_key{};
    int branch{};
    long scores_checked{},updates{},live_births{},eligible{},written{},frozen_births{};
    long altered{},predeath_harvests{},different_signs{},new_slots{};
    void charge(Arena& z,uint2 key,int* adj) {
        tick_key=key;
        for (int j=0;j<kCapacity;++j) {
            site[j]=-1;
            if (!z.w.alive(j)) continue;
            before[j]=z.w.ids()[j];
            site[j]=z.w.positions()[j];
            auto& controller=controllers[j];
            const auto& h=histories[j];
            const Vec v=controller.replay(h,branch,1023);
            const Vote expected=controller.scores(v);
            assert(std::equal(expected.begin(),expected.end(),adj+7*j));
            if (branch) altered+=expected!=controller.scores(controller.replay(h,0,1023));
            ++scores_checked;
        }
        Sense::charge(z,key,adj);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Pair expected=z.genes[j];
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int a:{0,1}) {
            const int parent=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const auto& donor=z.genes[parent].copy[(bits>>a)&1u];
            const int n=donor.size;
            auto& out=expected.copy[a];
            if (frozen) {
                assert(out.bases==donor.bases && out.size==n);
                continue;
            }
            if (n==0 || out.size!=n+1 || expected.copy[1-a].size>n) continue;
            const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
            const int from=int((std::uint64_t(draw.y)*unsigned(n))>>32);
            for (int k=offset(n);k<offset(n+1);++k) assert(out.bases[k]==0);
            out.bases[offset(n)]=Allele(sign_of(physical(expected,from,0)));
            for (int k=0;k<from;++k) out.bases[offset(n)+9+2*k]=
                Allele(sign_of(physical(expected,from,9+2*k)));
            if (extra::law) {
                const int aux=sign_of(physical(expected,from,1));
                out.bases[offset(n)+1]=Allele(aux);
                written+=aux!=0;
            }
            ++eligible;
        }
        Sense::birth(z,j,e,key);
        for (int a:{0,1}) assert(expected.copy[a].bases==z.genes[j].copy[a].bases);
        controllers[j]=Dense(expected,extra::law);
        assert(controllers[j].depth()==z.net[j].depth());
        assert(z.record[j].age==0);
        for (int v:z.net[j].h) assert(!v);
        histories[j]={};
        ++live_births;
        frozen_births+=frozen;
        new_slots+=before[j]!=0;
    }
    void after(Arena& z,std::uint64_t tick) {
        const auto current=observations(site.data(),gate::action,gate::amount,tick_key,extra::law);
        const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
            assert(current[j]==extra::observed[j]);
            if (extra::law==4) different_signs+=current[j]!=gate::amount[j];
            if (!z.w.alive(j) || z.w.ids()[j]!=before[j]) {
                predeath_harvests+=gate::amount[j]!=0;
                continue;
            }
            auto& h=histories[j];
            h.push(energy[j],current[j]);
            const auto& actual=z.record[j];
            assert(h.age==actual.age);
            for (int lag=1;lag<=std::min(h.age,6);++lag) {
                assert(h.energy[lag-1]==actual.back(lag));
                assert(h.aux[lag-1]==actual.aux_back(lag));
            }
            const auto expected=controllers[j].replay(h,0,1023);
            assert(std::equal(z.net[j].h.begin(),z.net[j].h.end(),expected.begin()));
            ++updates;
        }
        Sense::after(z,tick);
    }
};

void real_ticks(const std::string& path,int law) {
    reset(law);
    gate::stats={};
    gate::duration=2400;
    constexpr unsigned seed=3957669562u;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto w=std::make_unique<Live>(path+std::to_string(law));
    w->mode=1;
    w->pool=true;
    Test inspect;
    inspect.inspect=true;
    for (int block=0;block<2;++block) {
        w->q={};
        const auto c=play(*z,env,2400,144,true,inspect,*w);
        if (!law) assert(c.active==(block ? 512 : 493));
        coverage["development_ticks"]+=c.ticks;
        assert(c.checks==w->q.audited);
        assert(w->live_births==long(z->w.header()[kBirthCount]));
    }
    assert(w->closed && w->eligible==w->Spare::eligible && w->written==w->copied);
    coverage["development_births"]+=w->live_births;
    coverage["eligible_growths"]+=w->eligible;
    coverage["nonzero_auxiliary_copies"]+=w->written;
    coverage["live_score_vectors"]+=w->scores_checked;
    coverage["live_state_updates"]+=w->updates;
    coverage["reused_slots"]+=w->new_slots;
    coverage["harvesters_lost_before_state_update"]+=w->predeath_harvests;
    coverage["live_sign_changes"]+=w->different_signs;
    if (law==4) assert(w->different_signs==extra::changed);
    for (int branch=0;branch<4;++branch) {
        auto clone=std::make_unique<Arena>(*z);
        auto audit=std::make_unique<Live>(*w);
        audit->frozen=true;
        audit->pool=false;
        audit->q={};
        audit->branch=branch;
        extra::cut=branch>=2 ? branch-1 : 0;
        Test t;
        if (branch==1) { t.replace=3; t.from=2; }
        const auto c=play(*clone,env,48,384,false,t,*audit);
        assert(c.altered==audit->altered && c.decisions==audit->scores_checked-w->scores_checked);
        assert(c.births==audit->frozen_births && !c.changes.point_changes);
        coverage["frozen_births"]+=c.births;
        coverage["continuation_ticks"]+=c.ticks;
        coverage["live_score_vectors"]+=c.decisions;
        coverage["live_state_updates"]+=audit->updates-w->updates;
        coverage["live_altered_scores"]+=c.altered;
        if (law==0 && branch>=2) assert(!c.altered);
    }
    ++coverage["live_input_laws"];
}
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    sensory_check::permutations();
    sensory_check::synthetic_history();
    for (int law=0;law<=4;++law) sensory_check::real_ticks(argv[1],law);
    for (const auto& [key,v]:sensory_check::coverage) std::cout<<key<<' '<<v<<'\n';
    return std::cout.flush() ? 0 : 1;
}
