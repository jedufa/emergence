// Counterfactual reruns of actual 2,400-opening histories.
#include <cstdint>
#include <cassert>
#include <cstdio>
#include <vector>

namespace trial {
enum Mode { regular, cancel, gap, skip_one, skip_two, single, couple };
struct Target {
    unsigned mode{},child{},a{},b{},step{},site{},hits{},same{},any{};
    // Only the two selected founders are allowed to gather in the last two arms.
    bool permit(std::uint64_t id,std::uint64_t now) const {
        return now<2400 && (mode<single ||
                ((id==a || id==b) && (mode==couple || now+1==step)));
    }
    bool intervene(std::uint64_t u,std::uint64_t x,std::uint64_t y,
                   std::uint64_t tick,int location,std::uint64_t& next) {
        if (mode==regular || mode>=single || u!=child || hits) return false;
        assert(x==a && y==b && tick+1==step && unsigned(location)==site && next==u);
        ++hits;
        if (mode==gap) ++next;
        return mode==cancel || mode==gap;
    }
    unsigned offset(std::uint64_t u) const {
        return u==child && (mode==skip_one || mode==skip_two) ? mode-2 : 0;
    }
} target;
}

#define main opening_screen_main
#include "../opening/world.cpp"
#undef main

namespace {
struct FamilyAudit : Watch {
    std::FILE* births;
    explicit FamilyAudit(const std::string& path,std::FILE* out): Watch(path),births(out) {}
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Watch::birth(z,j,e,key);
        const auto step=z.w.header()[kNextAbsoluteTick];
        const auto a=e.parent_a_id,b=e.parent_b_id;
        const int x=gate::action[z.by_id.at(a)],y=gate::action[z.by_id.at(b)];
        auto& t=trial::target;
        assert((x==0 || (x==5 && t.permit(a,step-1))) && (y==0 || (y==5 && t.permit(b,step-1))));
        if (t.mode==trial::regular) {
            assert(a<b && b<e.agent_id);
            const std::uint32_t fields[]={unsigned(step),unsigned(e.agent_id),unsigned(a),unsigned(b),
                                          e.site_index,unsigned(x),unsigned(y)};
            assert(std::fwrite(fields,sizeof(fields),1,births)==1);
        } else if (a==t.a && b==t.b) {
            ++t.any;
            t.same+=step==t.step;
        }
    }
};

int go(int argc,char** argv) {
    auto& t=trial::target;
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed>>t.mode>>t.child>>t.a>>t.b>>t.step>>t.site)
        || t.mode>trial::couple) return 2;
    gate::duration=2400;
    const auto* path=argv[2];
    auto* out=std::fopen(path,"wb");
    assert(out);
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    FamilyAudit w(argv[1],out);
    for (int i=1;i<=2;++i) {
        auto& m=gate::stats;
        w.q={};
        const auto start=z->w.header()[kNextAbsoluteTick];
        Test test;
        test.inspect=true;
        const auto c=play(*z,env,2400,144,true,test,w);
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            w.q.zero_width+=z->net[j].size()==0;
            w.q.at_cap+=z->net[j].size()==6;
        }
        assert(w.closed && m.checked==c.decisions);
        if (!t.mode) {
            m.emit();
            std::cout<<gate::duration<<','<<w.first<<','<<w.grand<<','<<w.two<<','
                     <<seed<<",independent,source,"<<i<<','<<start<<','<<w.first_unit<<','<<w.first_deep;
            w.q.emit();
            c.emit();
        }
        m.resting=m.mixed=m.gathering=m.forage_plus=m.forage_minus=m.forage_zero=0;
        m.parent_fees=m.checked=m.gather_parents=0;
    }
    auto& wld=z->w;
    const auto* header=wld.header();
    const auto born=header[kBirthCount];
    const unsigned holes=t.mode==trial::gap ? 1 : t.offset(t.child);
    assert(header[kNextAgentId]==257+born+holes);
    assert(t.hits==unsigned(t.mode>0 && t.mode<trial::single));
    if (t.mode) {
        std::cout<<seed<<','<<t.mode<<','<<t.child<<','<<t.a<<','<<t.b<<','<<t.step<<','
                 <<t.site<<','<<t.hits<<','<<holes<<','<<t.any<<','<<t.same<<','
                 <<header[kNextAbsoluteTick]<<','<<born<<','<<header[kDeathCount]<<','<<z->live()<<'\n';
    } else {
        for (int j=0;j<kCapacity;++j) if (wld.alive(j)) {
            const std::uint32_t mark[]={0,unsigned(wld.ids()[j]),0,0,0,0,0};
            assert(std::fwrite(mark,sizeof(mark),1,out)==1);
        }
    }
    return !std::fclose(out) && std::cout.flush() ? 0 : 1;
}
}

int main(int argc,char** argv) { return go(argc,argv); }
