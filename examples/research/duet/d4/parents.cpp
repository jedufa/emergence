// Challenge one sampled individual, never its partner or offspring.
#include "readout.hpp"
#include "layout.hpp"
#define main d4_history_reference
#include "world.cpp"
#undef main

namespace {
struct Contribution {
    long ticks{},children{},paid{},gathers{},earned{},lost{},seen{};
};

struct Parent : Rescore {
    int selected;
    std::uint64_t initial[kCapacity]{};
    bool present[kCapacity]{};
    Contribution records[kCapacity]{};

    Parent(const Arena& src,const Census& w,int slot)
      :Rescore(w,slot<0 ? replay : one),selected(slot) {
        for (int j=0;j<kCapacity;++j) if (src.w.alive(j))
            initial[j]=field<std::uint64_t>(src.w.row,kAgentIdOffset)[j];
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Census::birth(z,j,e,key);
        assert(e.parent_a_id!=e.parent_b_id);
        for (auto id:{e.parent_a_id,e.parent_b_id}) {
            const int parent=z.by_id.at(id);
            if (initial[parent]==id) {
                assert(present[parent]);
                ++records[parent].children;
            }
        }
    }
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            different[j]=false;
            present[j]=z.w.alive(j) && z.w.ids()[j]==initial[j];
            if (!present[j] || j!=selected) continue;
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            if (h.age<2 || !net.size()) continue;
            ++records[j].seen;
            identity[j]=initial[j];
            int zero[6]{},values[6]{};
            net.apply(zero,values,h.back(1),limit);
            int* dst=scores+j*kActions;
            std::copy_n(dst,kActions,reference[j]);
            net.scores(values,z.env.gain,dst);
            different[j]=!std::equal(dst,dst+kActions,reference[j]);
            altered+=different[j];
        }
        Census::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        for (int j=0;j<kCapacity;++j) if (present[j]) {
            auto& x=records[j];
            ++x.ticks;
            x.paid+=fee[j];
            x.gathers+=gate::action[j]==5;
            x.earned+=std::max(0,gate::amount[j]);
            x.lost+=std::max(0,-gate::amount[j]);
        }
        Rescore::after(z,tick);
        assert(first<0 || (selected>=0 && std::uint64_t(uid)==initial[selected]));
    }
};

using Sample=std::array<int,16>;
void trial(const Arena& src,const Census& meter,const Layout& env,const Sample& picks,
           int risk,int slot,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Parent>(src,meter,slot);
    const auto mutation=z->w.header()[kMutationCount];
    const int duration=slot<0 && risk==384 ? challenge : 512;
    const auto c=play(*z,env,duration,risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    if (duration==challenge) keep_state(*z,path+"normal");
    for (int j:picks) if (slot<0 || slot==j) {
        const auto& x=w->records[j];
        assert(!z->w.alive(j) || z->w.ids()[j]!=w->initial[j]);
        const int age=src.record[j].age;
        assert(x.ticks>=1 && x.ticks+age<=512);
        std::cout<<risk<<' '<<(slot>=0)<<' '<<j<<' '<<w->initial[j]<<' '<<age
                 <<' '<<x.ticks<<' '<<x.children<<' '<<x.paid<<' '<<x.gathers<<' '<<x.earned
                 <<' '<<x.lost<<' '<<x.seen<<' '<<w->altered<<' '<<w->first<<'\n';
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
    auto meter=std::make_unique<Census>(root+"unused");
    meter->prefix.close();
    Budget b;
    snapshot_d4(stdin,true,seed,3,*model,*meter,b,3,8);
    assert(b.completed==blocks && b.ticks==blocks*span);
    keep_state(*model,root+"entry");
    Sample picks;
    std::ifstream donors(root+"sample");
    for (int& j:picks) {
        std::uint64_t id;
        int width;
        assert(donors>>j>>id>>width);
        assert(j>=0 && j<kCapacity && model->w.alive(j) && model->w.ids()[j]==id
               && model->net[j].size()==width);
    }
    Layout env(seed,true,true);
    const auto original=gate::stats;
    for (int risk:{384,288}) {
        gate::stats=original;
        trial(*model,*meter,env,picks,risk,-1,root);
        for (int j:picks) {
            gate::stats=original;
            trial(*model,*meter,env,picks,risk,j,root);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
