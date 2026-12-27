// Four paired histories and their optional restrictions. No replay state as input.
#define main opening_screen_main
#include "world.cpp"
#undef main
#define main opening_ledger_main
#include "../bias/replay.cpp"
#undef main
#include <bitset>
#include "witness.hpp"

namespace {
using Roots = std::bitset<kInitialPopulation>;
struct Family {
    Roots founders{};
    int height{};
    bool gathering_parent{};
};

struct LongWatch : Watch {
    Family family[kCapacity]{};
    Recorder recorder;
    Witness witness;
    explicit LongWatch(const std::string& path,std::FILE* log): Watch(path),recorder(log) {
        for (int j=0;j<kInitialPopulation;++j) family[j].founders.set(j);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Watch::birth(z,j,e,key);
        if (witness.out) witness.newborn(z,j);
        const auto x=z.by_id.at(e.parent_a_id),y=z.by_id.at(e.parent_b_id);
        const auto& a=family[x];
        const auto& b=family[y];
        const bool gathers=gate::action[x]==5 || gate::action[y]==5;
        family[j]=Family{a.founders|b.founders,1+std::max(a.height,b.height),
                         a.gathering_parent || b.gathering_parent || gathers};
    }
    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Watch::value(z,j,row,key,action,bad);
        if (witness.out) witness.choice(z,j,row,key,action,expected[j]);
    }
    void after(Arena& z,std::uint64_t tick) {
        Watch::after(z,tick);
        if (recorder.events) recorder.after(z,tick);
    }
    void roots(const Arena& z) const {
        Roots any,all;
        all.set();
        int high=0,via=0,n=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& f=family[j];
            assert(f.founders.any());
            any|=f.founders;
            all&=f.founders;
            high=std::max(high,f.height);
            via+=f.gathering_parent;
            ++n;
        }
        if (!n) all.reset();
        std::cout<<high<<','<<via<<','<<any.count()<<','<<all.count()<<',';
        for (const auto& x:{any,all}) for (int k=0;k<4;++k) {
            std::uint64_t bits=0;
            for (int b=0;b<64;++b) bits|=std::uint64_t(x[k*64+b])<<b;
            std::cout<<bits<<',';
        }
    }
};

void window(unsigned seed,const std::string& arm,Arena& z,LongWatch& w,const Habitat& env,
            const std::string& phase,int part,std::FILE* ledger) {
    auto& m=gate::stats;
    m.resting=m.mixed=m.gathering=m.forage_plus=m.forage_minus=m.forage_zero=0;
    m.parent_fees=m.checked=m.gather_parents=0;
    w.q={};
    const auto start=z.w.header()[kNextAbsoluteTick];
    const bool mild=phase=="source";
    Test test;
    if (phase=="short") {
        test.keep=2;
        test.pad=true;
    } else if (phase=="third") {
        test.replace=3;
        test.from=2;
    } else test.inspect=true;
    const auto c=play(z,env,mild ? 2400 : 3600,mild ? 144 : 384,true,test,w);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        w.q.zero_width+=z.net[j].size()==0;
        w.q.at_cap+=z.net[j].size()==6;
    }
    assert(!w.pool || mild);
    assert(w.closed && m.checked==c.decisions && c.checks==w.q.audited);
    assert(m.spent+m.hurt+m.old==kInitialPopulation);
    assert(m.resting+m.mixed+m.gathering==c.births);
    assert(m.gather_parents==m.mixed+2*m.gathering);
    assert(m.forage_plus+m.forage_minus+m.forage_zero==m.gather_parents);
    assert(!m.gather_parents || (gate::duration && mild && part==1));
    m.emit();
    w.roots(z);
    std::cout<<gate::duration<<','<<w.first<<','<<w.grand<<','<<w.two<<','
             <<seed<<','<<arm<<','<<phase<<','<<part<<','<<start<<','<<w.first_unit<<','<<w.first_deep;
    w.q.emit();
    c.emit();
    if (ledger) boundary(z,ledger,w.recorder.events);
}
}

int main(int argc,char** argv) {
    unsigned seed;
    std::string arm;
    if ((argc!=2 && argc!=5) || !(std::cin>>seed>>arm>>gate::duration) ||
        (arm!="own128" && arm!="pool128") || (gate::duration && gate::duration!=2400)) return 2;
    const bool solo=argc==5;
    auto* out=solo ? std::fopen(argv[2],"wbx") : nullptr;
    auto* log=solo ? std::fopen(argv[3],"wbx") : nullptr;
    if (solo && (!out || !log)) return 3;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    LongWatch w(argv[1],log);
    if (solo) {
        w.witness.out=std::fopen(argv[4],"wbx");
        if (!w.witness.out) return 3;
        std::fputs("event,step,uid,parent_a,parent_b,width,depth,action,short,third,"
                   "recent,second,older,site,intake\n",w.witness.out);
    }
    w.pool=arm=="pool128";
    if (solo) boundary(*z,out,log);
    for (int i=1;i<=24;++i) window(seed,arm,*z,w,env,"source",i,out);
    w.pool=false;
    if (!solo) for (std::string phase:{"short","third"}) {
        auto copy=std::make_unique<Arena>(*z);
        auto b=w;
        for (int i=1;i<=4;++i) window(seed,arm,*copy,b,env,phase,i,nullptr);
    }
    for (int i=1;i<=4;++i) window(seed,arm,*z,w,env,"hard",i,out);
    if (solo && (std::fclose(out) || std::fclose(log) || std::fclose(w.witness.out))) return 4;
    return std::cout.flush() ? 0 : 1;
}
