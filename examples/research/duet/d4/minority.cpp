#define D4_CONTRAST_ONLY
#include "comparator.cpp"
#include "readout.hpp"

namespace {
enum class Treatment { full, minus_extra, narrow, wide, originals, descendants, gather_rest, other_actions, treatments };
constexpr int entry_tick=blocks*span;
unsigned extras(const Arena& z,int j) { return identify(z,j,true).rows&~2u; }

struct ExtraRows : Rescore {
    Treatment arm;
    std::uint64_t next;
    long early{},late{},born{},first_birth{-1},early_changes{},late_changes{};
    bool changed_original{};

    ExtraRows(const Census& src,Treatment treatment,std::uint64_t first_new)
        :Rescore(src,treatment==Treatment::full || treatment==Treatment::narrow ? replay : one),
         arm(treatment),next(first_new) {}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Census::birth(z,j,e,key);
        assert(z.w.ids()[j]>=next);
        if (extras(z,j)) {
            ++born;
            if (first_birth<0) first_birth=z.w.header()[kNextAbsoluteTick]-1-entry_tick;
        }
    }

    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            different[j]=false;
            if (!z.w.alive(j)) continue;
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            identity[j]=z.w.ids()[j];
            bite[j]=h.age ? h.amounts[(h.age-1)%2] : 0;
            const bool original=z.w.ids()[j]<next;
            const auto target=identify(z,j,true).rows;
            if (target&~2u) ++(original ? early : late);
            int base[6]{},addition[6]{};
            for (int k=0;k<net.size();++k) {
                if (arm<Treatment::narrow || (k==1 && target&2u)) base[k]=net.h[k];
                if (k!=1 && (target&(1u<<k))) addition[k]=net.h[k];
            }
            int more[kActions]{};
            net.scores(addition,z.env.gain,more);
            net.scores(base,z.env.gain,reference[j]);
            int* dest=scores+j*kActions;
            if (arm<Treatment::narrow) assert(std::equal(dest,dest+kActions,reference[j]));
            for (int k=0;k<kActions;++k) {
                const bool special=k==5 || k==0;
                const bool add=arm==Treatment::wide || (arm==Treatment::originals && original) ||
                               (arm==Treatment::descendants && !original) ||
                               (arm==Treatment::gather_rest && special) || (arm==Treatment::other_actions && !special);
                dest[k]=reference[j][k]+(add ? 1 : arm==Treatment::minus_extra ? -1 : 0)*more[k];
                // Both partitions must reconstruct the wide score on their actions.
                if (arm==Treatment::gather_rest || arm==Treatment::other_actions)
                    assert(dest[k]-reference[j][k]==((special==(arm==Treatment::gather_rest)) ? more[k] : 0));
                different[j]|=dest[k]!=reference[j][k];
            }
            if (different[j]) {
                ++altered;
                ++(original ? early_changes : late_changes);
            }
        }
        Census::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t t) {
        const auto old=first;
        Rescore::after(z,t);
        if (old<0 && first>=0) changed_original=std::uint64_t(uid)<next;
    }
};

void examine(Arena& source,const Census& meter,const Layout& env,
             int offset,int arm,const std::string& path) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<ExtraRows>(meter,static_cast<Treatment>(arm),source.w.header()[kNextAgentId]);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,challenge,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(offset)+"-"+std::to_string(arm));
    int seen=0,retained=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        seen+=extras(*z,j)!=0;
        retained+=z->w.ids()[j]<w->next;
    }
    std::cout<<offset<<' '<<arm<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births<<' '<<c.risk
             <<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid<<' '<<w->altered
             <<' '<<w->first<<' '<<w->before<<' '<<w->after_action<<' '<<(w->first<0 ? -1 : int(w->changed_original))
             <<' '<<w->early<<' '<<w->late<<' '<<w->early_changes<<' '<<w->late_changes<<' '<<w->born
             <<' '<<w->first_birth<<' '<<seen<<' '<<retained<<std::endl;
}
}
int main(int argc,char** argv) {
    if (argc<5) return 2;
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
    const auto original=gate::stats;
    int extra=0;
    for (int j=0;j<kCapacity;++j) if (model->w.alive(j)) extra+=extras(*model,j)!=0;
    assert(extra==2);
    for (int i=4;i<argc;++i) {
        const int offset=std::stoi(argv[i]);
        assert(offset>=0 && offset<32);
        auto copy=env;
        for (int j=0;j<kSites;++j) copy.sites[j]=env.sites[(j&~31)|((j+offset)%32)];
        for (int arm=0;arm<int(Treatment::treatments);++arm) {
            gate::stats=original;
            examine(*model,*meter,copy,offset,arm,root);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
