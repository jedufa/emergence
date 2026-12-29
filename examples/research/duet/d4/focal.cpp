// Observe original carriers in their community. Perturb one identity per copy.
#define D4_CONTRAST_ONLY
#include "comparator.cpp"
#include "readout.hpp"

namespace {
constexpr int n_focal=32;
struct Count {
    long ticks{},children{},paid{},moves{},gathers{},attacks{},earned{},lost{},gains{};
};

struct Focal : Rescore {
    int selected;
    std::uint64_t initial[kCapacity]{};
    bool tracking[kCapacity]{};
    Count outcome[kCapacity]{};
    long available{};

    Focal(const Arena& src,const Census& meter,int treatment,int slot)
      :Rescore(meter,treatment),selected(slot) {
        for (int j=0;j<kCapacity;++j) if (src.w.alive(j))
            initial[j]=field<std::uint64_t>(src.w.row,kAgentIdOffset)[j];
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Census::birth(z,j,e,key);
        for (auto id:{e.parent_a_id,e.parent_b_id}) {
            const int parent=z.by_id.at(id);
            if (initial[parent]==id) {
                assert(tracking[parent]);
                ++outcome[parent].children;
            }
        }
    }
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            different[j]=false;
            tracking[j]=z.w.alive(j) && z.w.ids()[j]==initial[j];
            if (!tracking[j] || j!=selected) continue;
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            assert(kind(z,j)==2);
            identity[j]=initial[j];
            bite[j]=h.age ? h.amounts[(h.age-1)%2] : 0;
            int values[6]{};
            std::copy(net.h.begin(),net.h.end(),values);
            if (code==2 && bite[j]>0) {
                int changed[6]{};
                net.apply(h.pre(1),changed,std::clamp(h.back(1)-bite[j],1,32767),limit);
                values[1]=changed[1];
                ++available;
            } else if (code==4) {
                values[1]=0;
                ++available;
            } else if (code==6) {
                bool linked[6]{true,true};
                for (int k=2;k<net.size();++k) {
                    for (int i=0;i<k;++i)
                        linked[k]|=linked[i] && z.genes[j].edge(k,i,false);
                    if (!linked[k]) {
                        ++available;
                        values[k]=0;
                        break;
                    }
                }
            }
            int* dest=scores+j*kActions;
            std::copy_n(dest,kActions,reference[j]);
            net.scores(values,z.env.gain,dest);
            different[j]=!std::equal(dest,dest+kActions,reference[j]);
            altered+=different[j];
        }
        Census::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t t) {
        if (t<blocks*span+512) for (int j=0;j<kCapacity;++j) if (tracking[j]) {
            auto& x=outcome[j];
            ++x.ticks;
            const int act=gate::action[j],amount=gate::amount[j];
            x.paid+=fee[j];
            x.moves+=act>=1 && act<=4;
            x.gathers+=act==5;
            x.attacks+=act==6;
            x.earned+=std::max(0,amount);
            x.lost+=std::max(0,-amount);
            x.gains+=amount>0;
        }
        Rescore::after(z,t);
        assert(first<0 || (selected>=0 && std::uint64_t(uid)==initial[selected]));
    }
};

using Sample=std::array<int,n_focal>;
Sample select_carriers(Arena& z,unsigned seed) {
    std::vector<std::pair<std::pair<unsigned,std::uint64_t>,int>> ranked;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && kind(z,j)==2) {
        const auto id=z.w.ids()[j];
        const auto rank=counter_rng32({seed,1u},0xd4000050u,id,0,0);
        ranked.push_back({{rank,id},j});
    }
    assert(ranked.size()>=n_focal);
    std::sort(ranked.begin(),ranked.end());
    Sample out;
    for (int i=0;i<n_focal;++i) out[i]=ranked[i].second;
    return out;
}

void assay(const Arena& src,const Census& meter,const Layout& env,const Sample& picks,
           int risk,int shift,int arm,int slot,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Focal>(src,meter,arm,slot);
    const auto mutation=z->w.header()[kMutationCount];
    const int duration=arm==0 && risk==384 ? challenge : 512;
    const auto c=play(*z,env,duration,risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    if (duration==challenge) keep_state(*z,path+std::to_string(shift));
    for (int j:picks) if (slot<0 || slot==j) {
        const auto& x=w->outcome[j];
        assert(!z->w.alive(j) || z->w.ids()[j]!=w->initial[j]);
        const int age=src.record[j].age;
        assert(x.ticks>=1 && x.ticks+age<=512);
        std::cout<<risk<<' '<<shift<<' '<<arm<<' '<<j<<' '<<w->initial[j]<<' '<<age
                 <<' '<<x.ticks<<' '<<x.children<<' '<<x.paid<<' '<<x.moves<<' '<<x.gathers
                 <<' '<<x.attacks<<' '<<x.earned<<' '<<x.lost<<' '<<x.gains<<' '<<w->available
                 <<' '<<w->altered<<' '<<w->first<<'\n';
    }
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const auto root=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(root+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,true,true);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,root+"entry");
    const auto picks=select_carriers(*model,seed);
    const auto original=gate::stats;
    for (int risk:{384,144}) for (int shift:{0,1}) {
        auto copy=env;
        if (shift) for (int j=0;j<kSites;++j) copy.sites[j]=env.sites[j^16];
        gate::stats=original;
        assay(*model,*meter,copy,picks,risk,shift,0,-1,root);
        for (int arm:{4,2,6}) for (int j:picks) {
            gate::stats=original;
            assay(*model,*meter,copy,picks,risk,shift,arm,j,root);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
