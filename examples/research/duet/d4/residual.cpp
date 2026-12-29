// Challenge replays for the miss identified by the timing study.
#define D4_CONTRAST_ONLY
#include "comparator.cpp"
#include "readout.hpp"

namespace {
constexpr int entry_tick=blocks*span;
struct Cycle : Layout {
    Cycle(const Layout& src,int offset):Layout(src) {
        assert(moving && rate==8 && !d4::current.period);
        for (int j=0;j<kSites;++j) sites[j]=src.sites[(j&~31)|((j+offset)%32)];
    }
    bool spoiled(int site,std::uint64_t t,int pressure) const {
        assert(t>=entry_tick);
        return Layout::spoiled(site,entry_tick+8*((t-entry_tick)/32),pressure);
    }
};

struct Residual : Rescore {
    std::string path;
    Residual(const Census& src,int c,const std::string& p):Rescore(src,c),path(p) {}
    void charge(Arena& z,uint2 key,int* scores) {
        if (code<count) return Rescore::charge(z,key,scores);
        for (int j=0;j<kCapacity;++j) {
            different[j]=false;
            if (!z.w.alive(j)) continue;
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            identity[j]=z.w.ids()[j];
            bite[j]=h.age ? h.amounts[(h.age-1)%2] : 0;
            int values[6]{};
            if (code==count+1) {
                const auto targets=identify(z,j,true).rows;
                for (int k=0;k<net.size();++k) if (!(targets&(1u<<k))) values[k]=net.h[k];
            }
            int* dest=scores+j*kActions;
            std::copy_n(dest,kActions,reference[j]);
            net.scores(values,z.env.gain,dest);
            different[j]=!std::equal(dest,dest+kActions,reference[j]);
            altered+=different[j];
        }
        Census::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        Rescore::after(z,tick);
        if (tick+1==entry_tick+8192) keep_state(z,path+"-short");
    }
};

void assess(const Arena& src,const Census& meter,const Cycle& env,
            int offset,int code,const std::string& root) {
    auto z=std::make_unique<Arena>(src);
    const auto path=root+std::to_string(offset)+"-"+std::to_string(code);
    auto w=std::make_unique<Residual>(meter,code,path);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,challenge,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path);
    std::cout<<offset<<' '<<code<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births<<' '<<c.risk
             <<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid<<' '<<w->altered
             <<' '<<w->first<<' '<<w->before<<' '<<w->after_action<<' '<<w->amount<<'\n';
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
    for (int offset:{0,16,8,24}) {
        Cycle copy(env,offset);
        for (int code=0;code<=count+1;++code) {
            gate::stats=original;
            assess(*model,*meter,copy,offset,code,root);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
