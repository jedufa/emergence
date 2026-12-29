// Fork after a common settlement. No intervention enters developing populations.
#define D4_CONTRAST_ONLY
#include "comparator.cpp"

namespace {
constexpr int shared=8448, ring_ticks=2048, entry_tick=blocks*span, balanced=12288;
static_assert(shared+24*ring_ticks==entry_tick && balanced==6*ring_ticks);

struct PressureMeter : Census {
    using Census::Census;
    int common_end{};
    void after(Arena& z,std::uint64_t t) {
        Census::after(z,t);
        if (t+1==entry_tick+balanced) common_end=z.live();
    }
};

struct TestMap : Layout {
    explicit TestMap(const Layout& src,int speed):Layout(src) {
        assert((speed==8 || speed==16) && rate==8 && moving && !d4::current.period);
        rate=speed;
        for (int j=0;j<kSites;++j)
            assert(address(j,entry_tick)==src.patch(j,entry_tick));
    }
    int address(int j,std::uint64_t t) const {
        assert(t>=entry_tick);
        // Continue at the existing rank, then start the slower clock there.
        return patch(j,entry_tick*(rate/8)+(t-entry_tick));
    }
    bool spoiled(int j,std::uint64_t t,int pressure) const {
        const int p=address(j,t);
        return Environment::spoiled(64*(p/16)+2*(p%16),t,pressure);
    }
};

struct Physical {
    long ticks{},decisions{},births{},paid{},risk{},gathers{},earned{},lost{};
    void add(const ReadingCounts& c,const PressureMeter& w) {
        ticks+=c.ticks; decisions+=c.decisions; births+=c.births; paid+=w.q.paid;
        risk+=c.risk; gathers+=c.gathers; earned+=c.earned; lost+=c.lost;
    }
    void report(Arena& z,std::uint64_t next) const {
        long retained=0,narrow=0,wide=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            retained+=z.w.ids()[j]<next;
            narrow+=kind(z,j)==2;
            wide+=identify(z,j,true).rows!=0;
        }
        std::cout<<' '<<ticks<<' '<<decisions<<' '<<births<<' '<<paid<<' '<<risk
                 <<' '<<gathers<<' '<<earned<<' '<<lost<<' '<<z.live()<<' '<<retained
                 <<' '<<narrow<<' '<<wide<<'\n';
    }
};

void grow(Arena& z,PressureMeter& w,const Layout& env,Physical& log,int n,int level) {
    if (!z.live()) return;
    Test probe;
    probe.inspect=true;
    w.q={};
    const auto c=play(z,env,n,level,true,probe,w);
    assert(c.checks==w.q.audited && w.closed && (!z.live() || c.ticks==n));
    w.collect(c);
    log.add(c,w);
    assert(log.ticks==long(z.w.header()[kNextAbsoluteTick]) && log.risk==w.m.risk);
}

void trial(Arena& source,const PressureMeter& meter,const TestMap& env,
           const std::string& path,bool latest) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<PressureMeter>(meter);
    w->pool=false;
    w->frozen=true;
    w->q={};
    Test probe;
    if (latest) {
        // Include width-one recurrent controllers in the truncation.
        probe.keep=1;
        probe.replace=probe.from=1;
    }
    const auto before=z->w.header()[kMutationCount];
    const auto c=play(*z,env,challenge,384,false,probe,*w);
    assert(z->w.header()[kMutationCount]==before && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    Physical log;
    log.add(c,*w);
    keep_state(*z,path);
    std::cout<<"trial "<<env.rate<<' '<<latest<<' '<<w->common_end<<' '<<c.altered;
    log.report(*z,source.w.header()[kNextAgentId]);
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const std::string path=std::string(argv[1])+"/", perm=argv[4];
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    assert(perm.size()==22 && perm.front()=='L' && perm.back()=='H' &&
           std::count(perm.begin(),perm.end(),'L')==11 && std::count(perm.begin(),perm.end(),'H')==11);
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto start=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*start,seed,true);
    auto meter=std::make_unique<PressureMeter>(path+"prefix");
    meter->pool=true;
    meter->mode=1;
    const Layout env(seed,true,true);
    const auto first=start->w.header()[kNextAgentId];
    Physical pre;
    int early[2]{};
    for (int i=0;i<4;++i) {
        grow(*start,*meter,env,pre,i==3 ? shared-3*span : span,144);
        if (i<2) early[i]=start->live();
    }
    keep_state(*start,path+"settlement");
    std::cout<<"start "<<early[0]<<' '<<early[1];
    for (int level:{96,144,192,384}) {
        int bad=0;
        for (int j=0;j<kSites;++j) bad+=env.spoiled(j,shared,level);
        std::cout<<' '<<bad;
    }
    pre.report(*start,first);
    const auto original=gate::stats;
    for (int h=0;h<3;++h) {
        gate::stats=original;
        auto z=std::make_unique<Arena>(*start);
        auto w=std::make_unique<PressureMeter>(*meter);
        auto log=pre;
        int middle=0,before_neutral=0;
        const auto dest=path+std::to_string(h);
        std::cout<<"development "<<h<<' ';
        for (int i=0;i<24;++i) {
            const char band=!h || i>=22 ? 'M' : h==1 ? (i<11 ? 'L' : 'H') : perm[i];
            std::cout<<band;
            grow(*z,*w,env,log,ring_ticks,band=='M' ? 144 : band=='L' ? 96 : 192);
            if (i==10) middle=z->live();
            if (i==21) before_neutral=z->live();
        }
        keep_state(*z,dest);
        std::cout<<' '<<middle<<' '<<before_neutral;
        log.report(*z,start->w.header()[kNextAgentId]);
        const auto baseline=gate::stats;
        for (int speed:{8,16}) for (bool latest:{false,true}) {
            if (!z->live() && (h || latest || speed!=8)) continue;
            gate::stats=baseline;
            trial(*z,*w,TestMap(env,speed),dest+"-"+std::to_string(speed)+"-"+std::to_string(latest),latest);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
