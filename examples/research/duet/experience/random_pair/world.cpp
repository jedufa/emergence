#include "setup.hpp"
using namespace draw;
using std::string;

namespace {
// Verify the complete founder pairing permutation with the actual allele bytes.
int compare(const Arena& z,const Arena& other,bool split) {
    const auto* src=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    const auto* dst=field<std::int8_t>(other.w.row,kPolicyAllelesOffset);
    int neighbors=0;
    for (int j=0;j<kInitialPopulation;++j) {
        const int match=j%2 ? (j+128)%256 : j;
        const int partner=(j+(split ? 129 : 1))%256;
        for (int h:{0,1}) for (int l=0;l<kPolicyLoci;++l) {
            const int v=src[policy_allele_index(h,l,j)];
            assert(v==dst[policy_allele_index(h,l,match)] && abs(v)<=2);
            if (!(j%2)) assert(v==src[policy_allele_index(h,l,partner)]);
        }
        if (!(j%2)) for (int d=1;d<=4;++d) {
            auto* p=field<std::uint16_t>(z.w.row,kPositionOffset);
            neighbors+=movement_target(p[j],d)==p[partner];
        }
    }
    return neighbors;
}
}

int main() {
    unsigned seed;
    string name,route;
    if (!(std::cin>>seed>>name>>route) || (name!="near" && name!="split") ||
        (route!="panel" && route!="direct" && route!="gradual") ||
        (route=="gradual" && name=="split")) return 2;
    const bool split=name=="split";
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto other=std::make_unique<Arena>(*z);
    seed_policy(*z,seed,Model::all,split,1);
    seed_policy(*other,seed,Model::all,!split,1);
    const int neighbors=compare(*z,*other,split);
    other.reset();
    Tracker watch(128);
    const Habitat env(seed,interleaved,2,limit,60);
    auto step=[&](Arena& w,Tracker& b,const string& phase,int part) {
        bool source=phase=="source", wait=phase=="rise" || phase=="wait";
        const int risk=phase=="rise" ? 144+32*part : source || wait ? 144 : 384;
        const auto start=w.w.header()[kNextAbsoluteTick];
        Test test;
        if (phase=="short" || phase=="blind") {
            test.keep=2;
            test.pad=true;
        } else test.inspect=true;
        b.q={};
        const auto c=play(w,env,source || wait ? 2400 : 3600,risk,true,test,b);
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            b.q.zero_width+=w.net[j].size()==0;
            b.q.at_cap+=w.net[j].size()==6;
            const auto* packed=field<std::int32_t>(w.w.row,kExpressedPolicyOffset);
            for (int k=0;k<kActions;++k) assert(!(packed[expressed_policy_index(k,3,j)]&0x00ff0000u));
        }
        assert(c.checks==b.q.audited && start+c.ticks==w.w.header()[kNextAbsoluteTick]);
        std::cout<<neighbors<<','<<b.first<<','<<b.grand<<','<<b.two<<','<<risk<<','
                 <<seed<<','<<name<<','<<phase<<','<<part<<','<<start<<','<<b.first_unit<<','<<b.first_deep;
        b.q.emit();
        c.emit();
    };
    for (int i=1;i<=24;++i) step(*z,watch,"source",i);
    auto challenge=[&](Arena& w,Tracker& b,string phase) {
        for (int i=1;i<=4;++i) step(w,b,phase,i);
    };
    if (route=="panel") {
        auto w=std::make_unique<Arena>(*z);
        auto b=watch;
        challenge(*w,b,"short");
    }
    if (route!="gradual") {
        if (split || route=="direct") challenge(*z,watch,"hard");
        else {
            auto w=std::make_unique<Arena>(*z);
            auto b=watch;
            challenge(*w,b,"hard");
            *w=*z;
            b=watch;
            for (int i=1;i<=6;++i) step(*w,b,"wait",i);
            challenge(*w,b,"flat");
        }
    }
    if (!split && route!="direct") {
        for (int i=1;i<=6;++i) step(*z,watch,"rise",i);
        if (route=="panel") {
            auto w=std::make_unique<Arena>(*z);
            auto b=watch;
            challenge(*w,b,"blind");
        }
        challenge(*z,watch,"gradual");
    }
    return std::cout.flush() ? 0 : 1;
}
