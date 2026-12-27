// Predeclared single newborn intervention. All other changes belong to the simulator.
#include "exception.cpp"

namespace {
struct FirstBirth : Recovery {
    int arm,found{},matched{},modified{};
    unsigned char via[kCapacity][2]{};
    bool positive[kCapacity][2]{};
    int target=growth::link(3,0);
    explicit FirstBirth(const LongWatch& w,int a):Recovery(w),arm(a) {freeze=a>=3;}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto choice=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& g=z.genes[j];
        const bool child=e.agent_id==171459;
        bool valid=child && z.w.header()[kNextAbsoluteTick]==57601 &&
                   e.parent_a_id==170573 && e.parent_b_id==170807 && (choice&3u)==1u;
        for (int side:{0,1}) {
            int p=z.by_id.at(side ? e.parent_b_id : e.parent_a_id),k=(choice>>side)&1u;
            assert(j!=p);
            const auto& base=z.genes[p].copy[k];
            const auto& copy=g.copy[side];
            if (child) {
                valid &= base.size==4 && copy.size==4 && base.read(target)==0;
                if (valid) for (int l=0;l<int(base.bases.size());++l) {
                    const bool event=side==1 && l==target && !freeze;
                    valid &= copy.read(l)==base.read(l)+int(event);
                }
            }
            via[j][side]=child ? side+1 : via[p][k];
            positive[j][side]=(!child && positive[p][k] && copy.read(target)>0);
        }
        if (child) {
            assert(!found && !z.record[j].age);
            found=1;
            matched=valid;
            if (valid && arm>=1 && arm<=3) {
                int prev=g.get(target);
                g.copy[1].bases[target]=Allele(arm==3 ? 1 : 0);
                if (arm==2) g.copy[0].bases[target]=1;
                if (arm==2) assert(prev==g.get(target));
                modified=1;
                refresh(z,j);
            }
            positive[j][1]=valid && g.copy[1].read(target)>0;
        }
        LongWatch::birth(z,j,e,key);
    }

    void emit(Arena& z,unsigned key,int part) const {
        int n[3]{},keep=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            for (int s:{0,1}) {
                ++n[via[j][s]];
                keep+=positive[j][s];
                assert(!positive[j][s] || (via[j][s]==2 && z.genes[j].copy[s].read(target)>0));
            }
        }
        std::cerr<<key<<','<<arm<<','<<part<<','<<found<<','<<matched<<','<<modified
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
    unsigned key;
    while (std::cin>>key) {
        const Habitat field(key,interleaved,2,limit,60);
        for (int arm=0;arm<5;++arm) {
            auto copy=std::make_unique<Arena>(*z);
            auto w=std::make_unique<FirstBirth>(source,arm);
            for (int j=1;j<=4;++j) {
                window(seed,"pool128",*copy,*w,field,"hard",j,nullptr);
                w->emit(*copy,key,j);
            }
            if (copy->live()) snapshot(*copy,std::string(argv[3])+"/"+std::to_string(key)+"."+std::to_string(arm));
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 1;
}
