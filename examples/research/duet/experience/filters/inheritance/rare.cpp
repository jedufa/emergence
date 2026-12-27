#include <map>
#include "exception.cpp"

namespace {
int class_of(unsigned u) {
    // Membership bits for the nested sets of three, four and ten agents.
    if (u==171077 || u==171197 || u==171444) return 7;
    if (u==171390) return 6;
    if (u==171227 || u==171262 || u==170452 || u==170300 || u==171311 || u==171313) return 4;
    return 0;
}

struct Origin : Recovery {
    using Recovery::Recovery;
    int pedigree[kCapacity]{};
    unsigned id[kCapacity][2]{};
    long checked{};

    void start(Arena& z,int arm) {
        int changed=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const unsigned uid=z.w.ids()[j];
            pedigree[j]=class_of(uid);
            for (int side:{0,1}) id[j][side]=uid*2+side;
            auto& g=z.genes[j];
            if (arm==3 && (pedigree[j]&2)) {
                std::swap(g.copy[0],g.copy[1]);
                std::swap(id[j][0],id[j][1]);
                for (auto& pair:g.silent) std::swap(pair[0],pair[1]);
                const auto old=z.net[j].h;
                refresh(z,j);
                assert(old==z.net[j].h);
                ++changed;
            } else if ((arm==1 || arm==2) && (pedigree[j]&arm)) {
                assert(g.size()>=4);
                for (auto& t:g.copy) if (t.size>=4)
                    for (int k=0;k<kActions;++k) t.bases.at(motor(3,k))=0;
                refresh(z,j);
                ++changed;
            }
        }
        assert(changed==(arm==1 ? 3 : (arm==2 || arm==3 ? 4 : 0)));
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        LongWatch::birth(z,j,e,key);
        const auto choice=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        pedigree[j]=0;
        for (int side:{0,1}) {
            int p=z.by_id.at(side ? e.parent_b_id : e.parent_a_id);
            int k=(choice>>side)&1u;
            assert(j!=p && id[p][k]);
            pedigree[j]|=pedigree[p];
            id[j][side]=id[p][k];
            auto expected=z.genes[p].copy[k];
            if (!freeze) {
                expected.mutate(key,e.agent_id,side,z.rule.point);
                const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,side,0);
                const int next=move_size(expected.size,z.rule,draw.x);
                if (next!=expected.size) expected.edit(next);
            }
            assert(expected.size==z.genes[j].copy[side].size &&
                   expected.bases==z.genes[j].copy[side].bases);
            ++checked;
        }
    }

    void emit(Arena& z,unsigned key,int arm,int part) const {
        int families[3]{},copies[3]{};
        std::map<unsigned,int> roots;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            for (int k=0;k<3;++k) families[k]+=bool(pedigree[j]&(1<<k));
            for (int side:{0,1}) {
                unsigned ancestor=id[j][side];
                roots[ancestor]++;
                auto label=class_of(ancestor/2);
                assert(!(label&~pedigree[j]));
                for (int k=0;k<3;++k) copies[k]+=bool(label&(1<<k));
            }
        }
        std::cerr<<key<<','<<arm<<','<<part<<','<<checked;
        for (int n:families) std::cerr<<','<<n;
        for (int n:copies) std::cerr<<','<<n;
        for (auto [uid,n]:roots) std::cerr<<','<<uid<<':'<<n;
        std::cerr<<'\n';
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
            auto w=std::make_unique<Origin>(source);
            w->start(*copy,arm);
            for (int j=1;j<=4;++j) {
                w->freeze=arm==4 && j>=2;
                window(seed,"pool128",*copy,*w,field,"hard",j,nullptr);
                w->emit(*copy,key,arm,j);
            }
            snapshot(*copy,std::string(argv[3])+"/"+std::to_string(key)+"."+std::to_string(arm));
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 1;
}
