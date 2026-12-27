// Historical origin 57 only. No transferred individuals or genome replacement.
#include "start.hpp"
#include <bitset>
#include <fstream>
#include <set>
#include <stdexcept>

namespace {
using namespace launch;
using Uid=std::uint64_t;
constexpr unsigned seed=2001120458;
constexpr int blocks=kPolicyLoci/8;
static_assert(kPolicyLoci==112 && kRecombinationBlocks==16 && n==2);
using PolicyCopy=std::array<std::int8_t,kPolicyLoci>;
struct Individual {
    Uid a{},b{};
    int birth{},death{},site{},balance{},sex{},width{},depth{};
    int first{},first_balance{},children{},earn{},lose{},last{};
    PolicyCopy policy[2];
    std::array<int,blocks> source[2]{};
    std::bitset<kPolicyLoci> unchanged[2];
    int hops[2]{};
    int weight(int f,int k) const {
        int l=f*kActions+k;
        return midpoint_i8(policy[0][l],policy[1][l]);
    }
};

struct History : Ancestry {
    std::vector<Individual> people{1};
    std::ofstream family;
    std::ofstream path;
    std::set<int> watch;
    std::array<int,kCapacity> expected{};
    std::ofstream actual;
    int checked=0;
    int target=0,feature=-1,action=-1,pulse=0;
    int changed=0;
    History(const char* root) {
        if (!root) return;
        family.open(std::string(root)+"/family.csv");
        path.open(std::string(root)+"/choices.csv");
        actual.open(std::string(root)+"/actual.csv");
        actual << "tick,uid,action,intake\n";
        if (!actual || !family || !path) throw std::runtime_error("cannot open trace outputs");
        family << "uid,a,b,born,died,site,energy,sex,width,depth,first,paid_from,children,earned,lost";
        for (auto k:{"rest","gather"}) for (int h:{0,1})
            family << ',' << k << h << ',' << k << h << "_intact";
        family << ",source0,source1,hap0,hap1\n";
    }

    void arrive(Arena& z,int j,uint2 key,Uid a=0,Uid b=0) {
        World& w=z.w;
        const auto id=w.ids()[j];
        assert(id==people.size());
        auto& p=people.emplace_back();
        p.a=a;
        p.b=b;
        p.birth=int(w.header()[kNextAbsoluteTick]);
        p.balance=p.last=field<std::int16_t>(w.row,kEnergyOffset)[j];
        p.site=w.positions()[j];
        p.sex=field<std::int16_t>(w.row,kExpressedTraitOffset)[expressed_trait_index(0,j)]<0;
        p.width=z.net[j].size();
        p.depth=z.net[j].depth();
        auto* raw=field<std::int8_t>(w.row,kPolicyAllelesOffset);
        for (int c:{0,1}) {
            for (int l=0;l<kPolicyLoci;++l)
                p.policy[c][l]=raw[policy_allele_index(c,l,j)];
            if (!a) {
                p.source[c].fill(id);
                p.unchanged[c].set();
                continue;
            }
            const auto& parent=people[c ? b : a];
            for (int k=0;k<blocks;++k) {
                auto draw=child_recombination_bits(key,id,a,b,k);
                int h=(draw>>c)&1u;
                p.hops[c]|=h<<k;
                p.source[c][k]=parent.source[h][k];
                for (int l=k*8;l<(k+1)*8;++l) {
                    const auto v=child_mutation_draws(key,id,l);
                    unsigned x=c ? v.y : v.x;
                    const bool change=(x&65535u)<kMutationThresholdV2;
                    const int delta=change ? (x&65536u ? 1 : -1) : 0;
                    assert(p.policy[c][l]==clamp_i8(parent.policy[h][l]+delta));
                    p.unchanged[c][l]=parent.unchanged[h][l] && !change;
                }
            }
        }
        // Expression only. Do not write to the inheritable policy.
        if (!pulse && target==int(id) && feature>=0 && feature<kFeatures) omit(w,j);
    }

    void omit(World& w,int j) {
        assert(w.alive(j) && w.ids()[j]==unsigned(target) && feature>=0 && feature<kFeatures);
        ++changed;
        auto* weights=field<std::uint32_t>(w.row,kExpressedPolicyOffset);
        for (int k=0;k<kActions;++k) if (action<0 || k==action)
            weights[expressed_policy_index(k,feature/4,j)]&=~(255u<<(8*(feature%4)));
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Ancestry::birth(z,j,e,key);
        for (Uid id:{e.parent_a_id,e.parent_b_id}) {
            auto& p=people.at(id);
            const int k=z.by_id.at(id);
            const int paid=field<std::int16_t>(z.w.row,kEnergyOffset)[k];
            assert(paid+15==p.last && p.last>=60);
            if (!p.children) {
                p.first=int(e.absolute_tick)+1;
                p.first_balance=p.last;
                assert(p.balance+p.earn-p.lose>=p.first_balance);
            }
            ++p.children;
        }
        arrive(z,j,key,e.parent_a_id,e.parent_b_id);
    }

    void after(Arena& z,Uid tick) {
        auto& w=z.w;
        for (int j=0;j<kCapacity;++j) {
            auto& event=w.events[j];
            if (event.event_kind==1) people.at(event.agent_id).death=tick+1;
            if (!w.alive(j)) continue;
            auto& p=people.at(w.ids()[j]);
            const auto& r=z.record[j];
            assert(r.age+p.birth==int(tick+1));
            if (r.age && !p.children) {
                const int amount=r.amounts[(r.age-1)%2];
                if (amount>0) p.earn+=amount;
                if (amount<0) p.lose-=amount;
            }
            p.last=field<std::int16_t>(w.row,kEnergyOffset)[j];
        }
        if (pulse && (tick+2==unsigned(pulse) || tick+1==unsigned(pulse))) {
            const int j=z.by_id.at(target);
            assert(w.alive(j) && w.ids()[j]==unsigned(target));
            if (tick+2==unsigned(pulse)) omit(w,j);
            else express_genome(w.row,j);
        }
        if (!watch.empty()) choices(z);
    }

    void verify(Uid tick,const Uid* ids,const int* sites,const int* actions,const int* intake) {
        ++checked;
        if (watch.empty()) return;
        for (int j=0;j<kCapacity;++j) if (sites[j]>=0 && watch.contains(int(ids[j]))) {
            assert(actions[j]==expected[j]);
            actual << tick+1 << ',' << ids[j] << ',' << actions[j] << ',' << intake[j] << '\n';
        }
    }

    void choices(Arena& z);
    void save() {
        if (!family.is_open()) return;
        for (Uid id=1;id<people.size();++id) {
            const auto& p=people[id];
            family << id << ',' << p.a << ',' << p.b << ',' << p.birth << ',' << p.death
                   << ',' << p.site << ',' << p.balance << ',' << p.sex << ',' << p.width
                   << ',' << p.depth << ',' << p.first << ',' << p.first_balance
                   << ',' << p.children << ',' << p.earn << ',' << p.lose;
            for (int k:{0,5}) for (int c:{0,1})
                family << ',' << int(p.policy[c][7+k]) << ',' << p.unchanged[c][7+k];
            for (int c:{0,1}) {
                family << ',';
                for (int k=0;k<blocks;++k) family << (k ? " " : "") << p.source[c][k];
            }
            family << ',' << p.hops[0] << ',' << p.hops[1] << '\n';
        }
        assert(family.flush() && path.flush() && actual.flush());
    }
};

void History::choices(Arena& z) {
    // Reconstruct native scores from all 16 inputs and the two tracked
    // policy copies. Keep the memory term separate from the energy feature.
    expected.fill(-1);
    auto& w=z.w;
    const auto tick=w.header()[kNextAbsoluteTick];
    if (!tick) {
        path << "tick,uid,site,energy,action,no_energy,at30,at60,at160,no_circuit";
        for (auto k:{"score","bias","energy_w","clock_w","stock_w"}) for (int i=0;i<kActions;++i) path << ',' << k << i;
        for (auto k:{"value","weight","gap"}) for (int i=0;i<kFeatures;++i) path << ',' << k << i;
        path << '\n';
    }
    alignas(64) std::uint8_t row[kStateBytes];
    bool fresh=false;
    const auto key=rng_tick_key(w.header(),tick);
    for (int id:watch) {
        if (id>=int(people.size()) || people.at(id).death) continue;
        const int j=id<=256 ? id-1 : z.by_id.at(id);
        assert(w.alive(j) && w.ids()[j]==unsigned(id));
        if (!fresh) {
            std::memcpy(row,w.row,kStateBytes);
            ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
            for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
            fresh=true;
        }
        auto& p=people.at(id);
        const int s=w.positions()[j];
        auto u16=[&](int offset,int index){return int(field<std::uint16_t>(row,offset)[index]);};
        auto u8=[&](int offset){return int(field<std::uint8_t>(row,offset)[s]);};
        auto free=[&](int d){return u16(kOccupancyOffset,movement_target(s,d))==kEmpty ? 16 : -16;};
        const int values[kFeatures]{
            32,p.last/8-16,field<std::int16_t>(row,kHealthOffset)[j]/4-16,
            u16(kResourceOffset,s)/4-16,u8(kWdlActiveOffset)*8-16,u8(kJungleOffset)-16,
            u16(kEedImpactOffset,s)/4-16,u16(kEedPendingOffset,s)/4-16,
            u16(kScentOffset,s)/4-16,u16(kWasteOffset,s)/4-16,u16(kAgeOffset,j)/8-16,
            free(1),free(2),id%2 ? 16 : -16,tick%2 ? 16 : -16,
            u16(kResourceOffset,s)-u16(kEedImpactOffset,s)-u8(kTerrainOffset)*8
        };
        auto weight=[&](int f,int k) {
            const bool off=target==id && f==feature && (action<0 || k==action)
                      && (!pulse || int(tick)+1==pulse);
            return off ? 0 : p.weight(f,k);
        };
        int score[kActions],bias[kActions];
        auto& net=z.net[j];
        net.scores(net.h.data(),z.env.gain,bias);
        for (int k=0;k<kActions;++k) {
            score[k]=bias[k];
            for (int f=0;f<kFeatures;++f) score[k]+=clamp_i8(values[f])*weight(f,k);
        }
        auto choose=[&](int e,bool active=true) {
            int trial[kActions];
            for (int k=0;k<kActions;++k) trial[k]=score[k]-(active ? 0 : bias[k])+
                weight(1,k)*(clamp_i8(e/8-16)-clamp_i8(values[1]));
            return int(std::max_element(trial,trial+kActions)-trial);
        };
        expected[j]=choose(p.last);
        assert(expected[j]==controller_action(row,j,memory::mask,key,0,bias));
        assert(choose(p.last,false)==controller_action(row,j,memory::mask,key));
        path << tick+1 << ',' << id << ',' << s << ',' << p.last << ',' << expected[j]
             << ',' << choose(128) << ',' << choose(30) << ',' << choose(60)
             << ',' << choose(160) << ',' << choose(p.last,false);
        for (auto v:score) path << ',' << v;
        for (auto v:bias) path << ',' << v;
        for (int f:{1,14,15}) for (int k=0;k<kActions;++k) path << ',' << weight(f,k);
        for (auto v:values) path << ',' << int(clamp_i8(v));
        for (int f=0;f<kFeatures;++f) path << ',' << weight(f,5)-weight(f,0);
        for (int f=0;f<kFeatures;++f)
            path << ',' << int(clamp_i8(values[f]))*(weight(f,5)-weight(f,0));
        path << '\n';
    }
}

}

int main(int argc,char** argv) {
    History h(argc==2 ? argv[1] : nullptr);
    int parts;
    if (!(std::cin>>parts>>h.target>>h.feature>>h.action>>h.pulse) || parts<1 || parts>3) return 2;
    int id;
    while (std::cin>>id) h.watch.insert(id);
    auto z=create(seed,random_weights,false,false);
    const Habitat env(seed,energy,1,1023,60);
    auto& w=z->w;
    for (int j=0;j<kInitialPopulation;++j) {
        if (h.feature==16 && (h.target==-1 || h.target==int(w.ids()[j])))
            field<std::int16_t>(w.row,kEnergyOffset)[j]=30;
        h.arrive(*z,j,{});
    }
    if (!h.watch.empty()) h.choices(*z);
    for (int i=1;i<=parts;++i) {
        const auto o=play(*z,env,2400,144,true,Test{},h);
        std::cout << seed << ",1," << (h.target==-1 && h.feature==16) << ",0," << i
                  << ',' << h.first_tick << ',' << h.first_parent_birth << ',' << h.first_grow
                  << ',' << h.first_memory << ',' << h.founder_pairs << ',' << h.longest;
        o.emit();
    }
    if (h.target>0 && h.feature<kFeatures) assert(h.changed==1);
    assert(h.checked==int(w.header()[kNextAbsoluteTick]));
    h.save();
    return std::cout.flush() ? 0 : 1;
}
