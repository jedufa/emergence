// Change only the point mutation stream of extra memory, after development.
#include "exception.cpp"

namespace {
struct Streams : Recovery {
    using Recovery::Recovery;
    bool supply{},seen{},eligible{},changed{};
    int draw[2]{};
    int via[kCapacity][2]{};
    bool positive[kCapacity][2]{};
    long checked{};
    static constexpr int target=growth::link(3,0);

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto choice=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const bool child=e.agent_id==171459;
        bool valid=child && z.w.header()[kNextAbsoluteTick]==57601 &&
                   e.parent_a_id==170573 && e.parent_b_id==170807 && (choice&3u)==1u;
        auto& g=z.genes[j];
        for (int side:{0,1}) {
            int p=z.by_id.at(side ? e.parent_b_id : e.parent_a_id);
            int k=(choice>>side)&1u;
            assert(j!=p);
            auto copy=z.genes[p].copy[k];
            valid &= copy.size==4 && !copy.read(target);
            uint2 point_key=key;
            point_key.x^=point_mask;
            copy.mutate(point_key,e.agent_id,side,z.rule.point);
            const auto v=counter_rng4x32(key,0x71d101u,e.agent_id,side,0);
            const int next=move_size(copy.size,z.rule,v.x);
            if (next!=copy.size) copy.edit(next);
            assert(copy.size==g.copy[side].size && copy.bases==g.copy[side].bases);
            ++checked;
            valid &= copy.size==4;
            if (child) draw[side]=copy.read(target);
            via[j][side]=child ? side+1 : via[p][k];
            positive[j][side]=!child && positive[p][k] && copy.read(target)>0;
        }
        if (child) {
            assert(!seen && !z.record[j].age);
            seen=true;
            eligible=valid;
            if (valid && supply && draw[1]!=1) {
                g.copy[1].bases[target]=1;
                changed=true;
                refresh(z,j);
            }
            positive[j][1]=g.copy[1].read(target)>0;
        }
        LongWatch::birth(z,j,e,key);
    }

    void emit(Arena& z,unsigned field,int arm,int part) const {
        int n[3]{},keep=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
            for (int s:{0,1}) {
                ++n[via[j][s]];
                keep+=positive[j][s];
                assert(!positive[j][s] || (via[j][s]==2 && z.genes[j].copy[s].read(target)>0));
            }
        std::cerr<<field<<','<<arm<<','<<part<<','<<point_mask<<','<<seen<<','<<eligible
                 <<','<<draw[0]<<','<<draw[1]<<','<<changed<<','<<checked
                 <<','<<n[0]<<','<<n[1]<<','<<n[2]<<','<<keep<<'\n';
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=4 || !(std::cin>>seed)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int i=1;i<=24;++i) window(seed,"pool128",*z,source,env,"source",i,nullptr);
    source.pool=false;
    snapshot(*z,argv[2]);
    unsigned key,mask;
    while (std::cin>>key>>mask) {
        const Habitat field(key,interleaved,2,limit,60);
        for (int arm=0;arm<4;++arm) {
            auto copy=std::make_unique<Arena>(*z);
            auto w=std::make_unique<Streams>(source);
            w->supply=arm==2;
            point_mask=arm==0 ? 0u : mask;
            for (int j=1;j<=4;++j) {
                window(seed,"pool128",*copy,*w,field,arm==3 ? "third":"hard",j,nullptr);
                w->emit(*copy,key,arm,j);
            }
            if (copy->live()) snapshot(*copy,std::string(argv[3])+"/"+std::to_string(key)+"."+std::to_string(arm));
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 1;
}
