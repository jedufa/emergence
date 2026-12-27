#include "shadow.cpp"

namespace {
struct Lines : Parallel {
    using Parallel::Parallel;
    bool family_origin[kCapacity]{},recipient[kCapacity][2]{},edited[kCapacity][2]{};
    unsigned loss[3]{};
    void start(Arena& z,const std::vector<Change>& changes) {
        std::copy_n(z.genes,kCapacity,original);
        inject(z,changes);
        std::copy_n(z.genes,kCapacity,check);
        for (auto v:changes) {
            auto j=z.by_id.at(v.uid);
            family_origin[j]=recipient[j][0]=recipient[j][1]=edited[j][v.side]=true;
        }
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        compare=!freeze;
        Parallel::birth(z,j,e,key);
        const auto choice=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        family_origin[j]=false;
        for (int side:{0,1}) {
            int p=z.by_id.at(side ? e.parent_b_id : e.parent_a_id);
            int k=(choice>>side)&1u;
            assert(j!=p);
            family_origin[j]|=family_origin[p];
            recipient[j][side]=recipient[p][k];
            edited[j][side]=edited[p][k];
            if (freeze) {
                original[j].copy[side]=original[p].copy[k];
                check[j].copy[side]=check[p].copy[k];
                assert(check[j].copy[side].bases==z.genes[j].copy[side].bases);
            }
            assert(!edited[j][side] || recipient[j][side]);
        }
    }
    void after(Arena& z,std::uint64_t tick) {
        Follow::after(z,tick);
        bool has[3]{};
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            has[0]|=family_origin[j];
            has[1]|=recipient[j][0] || recipient[j][1];
            has[2]|=edited[j][0] || edited[j][1];
        }
        for (int k=0;k<3;++k) {
            assert(!loss[k] || !has[k]);
            if (!has[k] && !loss[k]) loss[k]=tick+1;
        }
    }
    void record(Arena& z,std::string name,int part,const std::string& path) {
        int relatives=0,copies=0,altered=0,residual=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            relatives+=family_origin[j];
            for (int side:{0,1}) {
                copies+=recipient[j][side];
                altered+=edited[j][side];
                bool differs=z.genes[j].copy[side].bases!=original[j].copy[side].bases;
                assert(!differs || edited[j][side]);
                assert(!recipient[j][side] || family_origin[j]);
                residual+=differs;
            }
        }
        std::cerr<<name<<','<<part<<','<<z.live()<<','<<relatives<<','<<copies<<','<<altered
                 <<','<<residual<<','<<loss[0]<<','<<loss[1]<<','<<loss[2]<<'\n';
        snapshot(z,path+"/"+name+"."+std::to_string(part));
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
    unsigned key;
    int n,extra;
    std::string mode;
    while (std::cin>>key>>mode>>n>>extra) {
        std::vector<Change> edits(n);
        for (auto& c:edits)
            if (!(std::cin>>c.uid>>c.side>>c.index>>c.old>>c.value>>c.group)) return 3;
        const Habitat field(key,interleaved,2,limit,60);
        std::string name=std::to_string(key)+"."+mode;
        auto copy=std::make_unique<Arena>(*z);
        auto w=std::make_unique<Lines>(source);
        w->start(*copy,edits);
        window(seed,"pool128",*copy,*w,field,"hard",1,nullptr);
        w->record(*copy,name,1,argv[3]);
        for (int i=-1;i<(extra ? 8 : 0);++i) {
            unsigned next=i<0 ? key : 4219000039u+10333u*i;
            const Habitat food(next,interleaved,2,limit,60);
            for (int arm=0;arm<(extra ? 3 : 1);++arm) {
                auto branch=std::make_unique<Arena>(*copy);
                auto obs=std::make_unique<Lines>(*w);
                obs->freeze=arm==2;
                std::string label=name+"."+std::to_string(next)+"."+std::to_string(arm);
                for (int j=2;j<=4;++j) {
                    window(seed,"pool128",*branch,*obs,food,arm==1 ? "third":"hard",j,nullptr);
                    obs->record(*branch,label,j,argv[3]);
                }
            }
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 4;
}
