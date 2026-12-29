#define D4_CONTRAST_ONLY
#include "comparator.cpp"

namespace {
constexpr int settle=6144, length_test=8192, entry_time=span*blocks;

struct Cycle : Layout {
    int start, width;
    Cycle(const Layout& src,int shift,int lag,int duration):Layout(src),start(entry_time+lag),width(duration) {
        assert(lag%2048==0 && src.moving && src.rate==8 && !d4::current.period);
        if (shift) for (int j=0;j<kSites;++j) sites[j]=src.sites[j^16];
    }
    bool spoiled(int site,std::uint64_t t,int pressure) const {
        assert(t>=start && pressure==384);
        return Layout::spoiled(site,entry_time+8*((t-start)/width),pressure);
    }
};

int prevalence(const Arena& z) {
    int carriers=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
        carriers+=identify(z,j,true).rows!=0;
    return carriers;
}

struct Losses : Contrast {
    int run[kCapacity]{},site[kCapacity]{};
    long deaths{},drained{},last_bad{},repeat_bad{},fatal_repeat{},meals{},empty{},early{},
         early_good{},early_bad{},early_repeat{},early_deaths{},early_drained{},early_harvests{};
    int elapsed{};
    Losses(const Census& w,int code):Contrast(w,code,true) {}
    void after(Arena& z,std::uint64_t t) {
        for (int j=0;j<kCapacity;++j) if (start[j]>=0) {
            const bool death=!z.w.alive(j) || newborn[j];
            const bool spent=gate::ready[j]<=0;
            const int food=gate::amount[j];
            assert(!spent || death);
            // Rests can separate harmful meals. Leaving the site or
            // consuming safe food ends the run. Never join across lives.
            if (start[j]!=site[j] || food>0) run[j]=0;
            site[j]=start[j];
            const bool repeat=food<0 && ++run[j]>1;
            deaths+=death;
            drained+=spent;
            last_bad+=spent && food<0;
            repeat_bad+=repeat;
            fatal_repeat+=spent && repeat;
            meals+=food!=0;
            empty+=gate::action[j]==5 && !food;
            if (elapsed<512) {
                ++early;
                early_good+=std::max(0,food);
                early_bad+=std::max(0,-food);
                early_repeat+=repeat;
                early_deaths+=death;
                early_drained+=spent;
                early_harvests+=gate::action[j]==5;
            }
            if (death) run[j]=0;
        }
        ++elapsed;
        Contrast::after(z,t);
    }
};

void panel(const Arena& origin,const Census& meter,const Layout& src,
           int shift,int lag,const std::string& path) {
    const auto stats=gate::stats;
    const auto before=prevalence(origin);
    for (int width:{8,32}) for (int mode:{0,1,2}) {
        gate::stats=stats;
        d4::current.regen=mode!=1;
        auto z=std::make_unique<Arena>(origin);
        auto w=std::make_unique<Losses>(meter,mode==2 ? 4 : 0);
        const auto initial_mutation=z->w.header()[kMutationCount];
        const int initial=z->live();
        Cycle env(src,shift,lag,width);
        const auto c=play(*z,env,length_test,384,false,Test{},*w);
        assert(initial_mutation==z->w.header()[kMutationCount] && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts &&
               w->audited_births==meter.audited_births+c.births);
        assert(c.active+w->deaths==initial+c.births && c.gathers==w->empty+w->meals &&
               w->elapsed==c.ticks && w->repeat_bad<=c.bad);
        const auto key=std::to_string(shift)+"-"+std::to_string(lag)+"-"+
                       std::to_string(width)+"-"+std::to_string(mode);
        keep_state(*z,path+key);
        std::cout<<shift<<' '<<lag<<' '<<width<<' '<<mode<<' '<<initial<<' '<<before<<' '
                 <<c.ticks<<' '<<c.active<<' '<<prevalence(*z)<<' '<<c.decisions<<' '<<c.births<<' '
                 <<c.risk<<' '<<c.gathers<<' '<<c.good<<' '<<c.bad<<' '<<w->empty<<' '<<c.earned<<' '
                 <<c.lost<<' '<<w->q.paid<<' '<<w->altered<<' '<<w->m.low_stock-meter.m.low_stock<<' '
                 <<w->deaths<<' '<<w->drained<<' '<<w->last_bad<<' '<<w->repeat_bad<<' '
                 <<w->fatal_repeat<<' '<<w->early<<' '<<w->early_good<<' '<<w->early_bad<<' '
                 <<w->early_repeat<<' '<<w->early_deaths<<' '<<w->early_drained<<' '
                 <<w->early_harvests<<'\n';
    }
    d4::current.regen=true;
    gate::stats=stats;
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const auto path=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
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
    keep_state(*model,path+"entry");
    const auto stats=gate::stats;
    for (int shift:{0,1}) {
        gate::stats=stats;
        panel(*model,*meter,env,shift,0,path);
        Cycle original(env,shift,0,8);
        for (int ticks:{settle,settle+length_test}) {
            gate::stats=stats;
            auto z=std::make_unique<Arena>(*model);
            auto w=std::make_unique<Losses>(*meter,0);
            const auto c=play(*z,original,ticks,384,false,Test{},*w);
            assert(c.births==w->audited_births && !c.changes.point_changes &&
                   !c.changes.up_attempts && !c.changes.down_attempts);
            keep_state(*z,path+std::to_string(shift)+"-run-"+std::to_string(ticks));
            if (ticks==settle && c.active) panel(*z,*w,env,shift,settle,path);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
