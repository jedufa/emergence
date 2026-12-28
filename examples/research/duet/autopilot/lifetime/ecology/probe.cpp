// The disposable build calls living_probe after late.cpp writes its full
// historical entry and prefix. The unchanged historical tree is read-only.
#include "../longitudinal/late.cpp"

namespace {
constexpr int entry_tick=57600;
enum Arm { reversal, steady, scrambled, neutral, reset_private, sham };
struct Offer : Habitat {
    bool harmful{};
    explicit Offer(unsigned seed) : Habitat(seed,interleaved,2,limit,60) {}
    bool spoiled(int,std::uint64_t,int) const { return harmful; }
};

int trait(const World& w,int j,int k) {
    return std::abs(int(field<std::int16_t>(w.row,kExpressedTraitOffset)[expressed_trait_index(k,j)]));
}

void isolate(Arena& z,int j) {
    auto& w=z.w;
    auto* used=field<std::uint16_t>(w.row,kOccupancyOffset);
    auto* live=field<std::uint32_t>(w.row,kAliveWordsOffset);
    assert(w.alive(j));
    int removed=0;
    for (int k=0;k<kCapacity;++k) if (k!=j && w.alive(k)) {
        assert(used[w.positions()[k]]==k);
        used[w.positions()[k]]=kEmpty;
        clear_alive(live,k);
        ++removed;
    }
    assert(std::count(used,used+kSites,kEmpty)==kSites-1 && used[w.positions()[j]]==j);
    assert(z.live()==1+removed);
    w.header()[kActiveCount]=1;
    // The W32 invariant includes all removed peers. This is bookkeeping
    // inside the evaluation copy, never an assay death or lifecycle event.
    w.header()[kDeathCount]+=removed;
}

void entry(Arena& z,int j) {
    auto& w=z.w;
    const auto& net=z.net[j];
    const auto& h=z.record[j];
    const auto age=field<std::uint16_t>(w.row,kAgeOffset)[j];
    const auto energy=field<std::int16_t>(w.row,kEnergyOffset)[j];
    assert(h.age==age && h.back(1)==energy);
    std::cout<<"entry "<<w.ids()[j]<<' '<<j<<' '
             <<field<std::uint64_t>(w.row,kParentAIdOffset)[j]<<' '
             <<field<std::uint64_t>(w.row,kParentBIdOffset)[j]<<' '
             <<age<<' '<<w.positions()[j]<<' '<<energy<<' '
             <<field<std::int16_t>(w.row,kHealthOffset)[j]<<' '
             <<384+(trait(w,j,6)&127)<<' '<<4+(trait(w,j,2)&3)<<' '
             <<1+(trait(w,j,1)&1)<<' '<<net.size()<<' '<<z.live()-1;
    for (int lag=4;lag>0;--lag) std::cout<<' '<<h.back(lag);
    for (int x:net.h) std::cout<<' '<<x;
    const auto* policy=field<std::int32_t>(w.row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a) for (int f=0;f<kFeatures;++f) {
        const auto pack=unsigned(policy[expressed_policy_index(a,f/4,j)]);
        std::cout<<' '<<int(std::int8_t((pack>>(8*(f%4)))&255u));
    }
    std::cout<<'\n';
}

// Record one genuine native decision. No scores, event fields, private
// updates, ages, energy balances or actions are supplied by the observer.
void decision(Arena& z,Loop& meter,Offer& env,int j,int cue,bool good) {
    auto& w=z.w;
    const auto uid=w.ids()[j],tick=w.header()[kNextAbsoluteTick];
    const auto mutation=w.header()[kMutationCount],births=w.header()[kBirthCount];
    const auto deaths=w.header()[kDeathCount];
    assert(w.alive(j) && z.live()==1 && !(memory::mask&kRandomTies));
    const auto* age=field<std::uint16_t>(w.row,kAgeOffset);
    const auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
    const auto* health=field<std::int16_t>(w.row,kHealthOffset);
    const int site=w.positions()[j],a0=age[j],e0=energy[j],h0=health[j];
    const auto hidden=z.net[j].h;
    assert(a0==z.record[j].age && e0>0 && h0>0);
    field<std::uint16_t>(w.row,kResourceOffset)[site]=512;
    field<std::uint16_t>(w.row,kScentOffset)[site]=65+64*cue;
    env.harmful=!good;

    live_score={};
    live_score.enabled=true;
    const auto c=play(z,env,1,0,false,Test{},meter);
    live_score.enabled=false;

    const bool alive=w.alive(j);
    const int action=gate::action[j],amount=gate::amount[j];
    const int movement=action>=1 && action<=4 ? movement_debit(w.row,j,nullptr) : 0;
    assert(c.decisions==1 && c.ticks==1 && !c.births && !c.altered && !meter.audited_births);
    assert(w.header()[kMutationCount]==mutation && w.header()[kBirthCount]==births);
    assert(!c.changes.point_changes && !c.changes.up_attempts && !c.changes.down_attempts);
    assert(w.ids()[j]==uid && w.header()[kNextAbsoluteTick]==tick+1 && age[j]==a0+1);
    assert(w.header()[kDeathCount]==deaths+!alive && w.count==int(!alive));
    if (!alive) assert(w.events[j].event_kind==1 && w.events[j].agent_id==uid);
    assert(live_score.calls==1 && live_score.features[8]==16*cue);
    assert(live_score.stock>=7 && c.risk==!good);
    assert(action==std::max_element(live_score.scores,live_score.scores+kActions)-live_score.scores);
    assert(amount==c.earned-c.lost && c.gathers==(action==5));
    assert(amount==(action==5 ? (good ? 1 : -1)*(4+(trait(w,j,2)&3)) : 0));
    assert(e0==gate::before[j] && energy[j]==gate::ready[j]);
    assert(energy[j]==e0-gate::fee[j]-(action!=0)-movement+amount);
    assert(z.record[j].age==a0+alive);
    if (alive) assert(z.record[j].back(1)==energy[j]);
    std::cout<<"step "<<tick<<' '<<uid<<' '<<a0<<' '<<site<<' '<<w.positions()[j]
             <<' '<<cue<<' '<<good<<' '<<live_score.stock<<' '<<action
             <<' '<<e0<<' '<<gate::fee[j]<<' '<<movement<<' '<<amount<<' '<<energy[j]
             <<' '<<h0<<' '<<health[j]<<' '<<alive
             <<' '<<int(field<std::uint8_t>(w.row,kTerrainOffset)[w.positions()[j]]);
    for (int x:hidden) std::cout<<' '<<x;
    for (int x:z.net[j].h) std::cout<<' '<<x;
    for (int x:live_score.features) std::cout<<' '<<x;
    for (int x:live_score.scores) std::cout<<' '<<x;
    std::cout<<'\n';
}

std::unique_ptr<Loop> observer(const Loop& parent) {
    auto w=std::make_unique<Loop>(parent);
    w->pool=false;
    w->frozen=true;
    w->q={};
    return w;
}

// A separate fixed-policy handshake. The copies are never study subjects.
// Only the policy and physiology are set here. Native play chooses the act.
void calibrate(const Arena& source,const RosterSample& parent,int j) {
    for (int code=0;code<10;++code) {
        auto z=std::make_unique<Arena>(source);
        auto w=observer(parent);
        auto* row=z->w.row;
        auto* genes=field<std::int8_t>(row,kPolicyAllelesOffset);
        const int chosen=code<5 ? -1 : (code<9 ? code-4 : 6);
        for (int h:{0,1}) for (int l=0;l<kPolicyLoci;++l) {
            const bool on=chosen<0 ? l==8*kActions+5 : l==chosen;
            genes[policy_allele_index(h,l,j)]=int(on);
        }
        express_genome(row,j);
        z->genes[j].reset(0);
        z->net[j].express(z->genes[j],false);
        field<std::int16_t>(row,kEnergyOffset)[j]=code==4 ? 1 : 30;
        field<std::int16_t>(row,kHealthOffset)[j]=100;
        Offer env(parent.seed);
        std::cout<<"fixture "<<code<<'\n';
        decision(*z,*w,env,j,code<2 ? -1 : 1,code%2==1);
        assert(gate::action[j]==(chosen<0 ? (code<2 ? 0 : 5) : chosen));
        assert(z->w.alive(j)==(code!=4));
    }
}
}

void living_probe(Arena& z,const RosterSample& parent) {
    std::uint64_t uid;
    int first,second,polarity;
    if (!(std::cin>>uid>>first>>second>>polarity)) std::abort();
    const int j=parent.chosen;
    assert(j>=0 && first>=16 && second>=16 && first+second+16<=256);
    int cue[256],other[256];
    const int n=first+second+16;
    for (int t=0;t<n;++t) if (!(std::cin>>cue[t]>>other[t])) std::abort();
    if (!z.w.alive(j) || z.w.ids()[j]!=uid) {
        for (int k=0;k<kCapacity;++k) assert(!z.w.alive(k) || z.w.ids()[k]!=uid);
        std::cout<<"lost "<<uid<<'\n';
        return;
    }
    assert(z.w.header()[kNextAbsoluteTick]==entry_tick);
    entry(z,j);
    isolate(z,j);
    calibrate(z,parent,j);
    for (int initial:{polarity,-polarity}) for (int arm=reversal;arm<=sham;++arm) {
        auto fork=std::make_unique<Arena>(z);
        auto w=observer(parent);
        Offer env(parent.seed);
        std::cout<<"branch "<<initial<<' '<<arm<<'\n';
        for (int t=0;t<n && fork->live();++t) {
            if ((t==first || t==first+second) && (arm==sham || arm==reset_private)) {
                auto values=fork->net[j].h;
                if (arm==reset_private) std::fill(values.begin(),values.end(),0);
                fork->net[j].h=values;
            }
            const bool flip=arm!=steady && t>=first && t<first+second;
            const int sign=flip ? -initial : initial;
            const bool good=(arm==scrambled ? other[t] : cue[t])==sign;
            decision(*fork,*w,env,j,arm==neutral ? 0 : cue[t],good);
        }
    }
}
