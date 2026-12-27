// Each parallel copy follows the factual pedigree without controlling actions.
#include "exception.cpp"

namespace {
struct Parallel : Recovery {
    using Recovery::Recovery;
    growth::Pair original[kCapacity],check[kCapacity];
    bool compare=true;
    long checked{};

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Follow::birth(z,j,e,key);
        if (!compare) return;
        ++checked;
        const auto choice=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int side:{0,1}) {
            int p=z.by_id.at(side ? e.parent_b_id : e.parent_a_id);
            int which=(choice>>side)&1u;
            assert(p!=j);
            for (auto* pool:{original,check}) {
                auto& t=pool[j].copy[side];
                t=pool[p].copy[which];
                t.mutate(key,e.agent_id,side,z.rule.point);
                const auto v=counter_rng4x32(key,0x71d101u,e.agent_id,side,0);
                const int next=move_size(t.size,z.rule,v.x);
                assert(!z.rule.duplicate);
                if (next!=t.size) t.edit(next);
            }
            const auto& factual=z.genes[j].copy[side];
            assert(factual.bases==check[j].copy[side].bases && factual.size==check[j].copy[side].size);
            assert(factual.size==original[j].copy[side].size);
        }
    }

    void install(Arena& z,int variant) const {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            for (int side:{0,1}) {
                auto& b=z.genes[j].copy[side].bases;
                const auto& a=original[j].copy[side].bases;
                assert(a.size()==b.size());
                for (int k=0;k<int(a.size());++k) if (a[k]!=b[k]) {
                    bool pair=k==motor(1,0) || k==motor(1,5);
                    assert((k>=motor(1,0) && k<=motor(1,6)) ||
                           k==input(2) || k==growth::link(2,0));
                    if (variant==1 || (variant==2 && pair) || (variant==3 && !pair)) b[k]=a[k];
                }
            }
            refresh(z,j);
        }
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    int n;
    if (argc!=4 || !(std::cin>>seed>>n)) return 2;
    std::vector<Change> edits(n);
    for (auto& c:edits)
        if (!(std::cin>>c.uid>>c.side>>c.index>>c.old>>c.value>>c.group)) return 3;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int i=1;i<=24;++i) window(seed,"pool128",*z,source,env,"source",i,nullptr);
    source.pool=false;
    snapshot(*z,argv[2]);
    unsigned key;
    while (std::cin>>key) {
        const Habitat field(key,interleaved,2,limit,60);
        std::string base=std::string(argv[3])+"/"+std::to_string(key);
        auto copy=std::make_unique<Arena>(*z);
        auto w=std::make_unique<Parallel>(source);
        std::copy_n(copy->genes,kCapacity,w->original);
        w->inject(*copy,edits);
        std::copy_n(copy->genes,kCapacity,w->check);
        window(seed,"pool128",*copy,*w,field,"hard",1,nullptr);
        snapshot(*copy,base+".before");
        w->compare=false;
        w->revert(*copy,3);
        assert(w->checked==w->newborns);
        w->census(*copy,key,"clean",1);
        for (int variant=0;variant<4;++variant) {
            auto state=std::make_unique<Arena>(*copy);
            w->install(*state,variant);
            assert(!std::memcmp(copy->w.row,state->w.row,kStateBytes));
            snapshot(*state,base+".v"+std::to_string(variant));
            for (int i=-1;i<(key==4060030590u ? 12 : 0);++i) {
                unsigned next=i<0 ? key : 4218000013u+10289u*i;
                const Habitat food(next,interleaved,2,limit,60);
                for (int freeze:{0,1}) {
                    auto branch=std::make_unique<Arena>(*state);
                    auto obs=std::make_unique<Parallel>(*w);
                    obs->freeze=freeze;
                    std::string label=std::to_string(next)+"."+std::to_string(variant)+"."+std::to_string(freeze);
                    for (int j=2;j<=4;++j) {
                        window(seed,"pool128",*branch,*obs,food,"hard",j,nullptr);
                        obs->census(*branch,key,label,j);
                    }
                }
            }
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 4;
}
