// One selected pressure history. No private state, genome or fee is edited.
#define D4_CONTRAST_ONLY
#include "comparator.cpp"
#include "readout.hpp"

namespace {
constexpr unsigned entry_at=blocks*span;
enum Intervention {
    intact, sham, latest_only, two_only, three_only, six_only, quiet_all, entry_only, born_only,
    quiet_old, quiet_masked, quiet_union, keep_masked, keep_union,
    truncate_masked, truncate_union, truncate_other, omit_gain, omit_loss, settings
};

struct Motif {
    unsigned old{},targets{},unreachable{};
    unsigned masked() const { return targets & ~old; }
};

Motif classify(const Arena& z,int j) {
    Motif m;
    m.old=identify(z,j,true).rows;
    const auto& net=z.net[j];
    unsigned direct=0;
    for (int k=0;k<net.size();++k) {
        const auto& u=net.units[k];
        int n=0,from=-1,weight=0;
        for (int i=u.begin;i<u.end;++i) {
            const auto e=net.edges[i];
            assert(e.from<k);
            if (m.unreachable&(1u<<e.from)) continue;
            ++n;
            from=e.from;
            weight=e.weight;
        }
        // A self-link cannot move the zero initial state without input.
        if (!u.sense && !n) m.unreachable|=1u<<k;
        if (!u.sense || u.self) continue;
        if (!n) direct|=1u<<k;
        if (n==1 && (direct&(1u<<from)) && weight*net.units[from].sense==-u.sense
                && (u.out[5]-u.out[0])*u.sense>0) m.targets|=1u<<k;
    }
    assert(!(m.old&~m.targets));
    return m;
}

void counts(Arena& z) {
    int narrow=0,wide=0,masked=0,both=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto m=classify(z,j);
        narrow+=bool(m.old&2u);
        wide+=m.old!=0;
        masked+=m.masked()!=0;
        both+=m.old && m.masked();
    }
    std::cout<<' '<<z.live()<<' '<<narrow<<' '<<wide<<' '<<masked<<' '<<both;
}

struct Exposure : Layout {
    Exposure(const Layout& original,int speed,int shift):Layout(original) {
        rate=speed;
        assert(!d4::current.period && moving && (speed==8 || speed==16));
        for (int i=0;i<kSites;++i) sites[i]=original.sites[i^shift];
    }
    bool spoiled(int i,std::uint64_t t,int level) const {
        // Same initial rank for both rates. The field has no seasonal clock.
        return Layout::spoiled(i,t+entry_at*(rate/8-1),level);
    }
};

struct MaskedProbe : Rescore {
    unsigned rate,shift;
    std::uint64_t next;
    Motif family[kCapacity]{},founding[kCapacity]{};
    int origin[kCapacity][2]{};
    int minimum=513,low_tick{},balanced{};
    long old{},masked{},both{},clipped{},newborns{},eligible{};

    MaskedProbe(Arena& z,const Census& src,int mode,int r,int s)
        : Rescore(src,mode),rate(r),shift(s),next(z.w.header()[kNextAgentId]) {
        static_assert(int(intact)==int(replay));
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            founding[j]=family[j]=classify(z,j);
            for (int a:{0,1}) origin[j][a]=2*j+a;
        }
        if (code==intact) sample(z,0);
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Census::birth(z,j,e,key);
        family[j]=classify(z,j);
        const auto draw=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int a:{0,1}) {
            const int parent=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int side=(draw>>a)&1u;
            const auto& source=z.genes[parent].copy[side];
            const auto& child=z.genes[j].copy[a];
            assert(parent!=j && source.size==child.size && source.bases==child.bases);
            origin[j][a]=origin[parent][side];
        }
    }

    void sample(Arena& z,int t) const {
        bool seen[2*kCapacity]{};
        int origins=0,carried=0,hidden=0,entry_live=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            entry_live+=z.w.ids()[j]<next;
            for (int a:{0,1}) {
                const int k=origin[j][a];
                origins+=!seen[k];
                seen[k]=true;
                carried+=founding[k/2].old!=0;
                hidden+=founding[k/2].masked()!=0;
            }
        }
        std::cout<<"lineage "<<rate<<' '<<shift<<' '<<t;
        counts(z);
        std::cout<<' '<<entry_live<<' '<<origins<<' '<<carried<<' '<<hidden<<'\n';
    }

    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            const auto m=family[j];
            identity[j]=z.w.ids()[j];
            bite[j]=h.age ? h.amounts[(h.age-1)%2] : 0;
            const int e=h.age ? h.back(1) : 0, prior=h.age>=2 ? h.back(2) : 0;
            const int delta=e-std::min(prior,limit);
            newborns+=h.age==0;
            masked+=m.masked()!=0;
            old+=m.old!=0;
            both+=m.old && m.masked();
            clipped+=m.targets && (prior>limit || std::abs(delta)>limit);
            int values[6]{},fresh[6]{};
            const bool entrant=z.w.ids()[j]<next;
            const bool drop=code==latest_only || (code==entry_only && entrant) || (code==born_only && !entrant);
            const bool cut=code>=truncate_masked && code<=truncate_other;
            const bool omit=(code==omit_gain && bite[j]>0) || (code==omit_loss && bite[j]<0);
            if (drop || cut || code==sham || (code>=two_only && code<=six_only)) {
                const int n=code==sham ? 128 : code==two_only ? 2 : code==three_only ? 3 : code==six_only ? 6 : 1;
                h.replay(net,limit,fresh,n);
            } else if (omit) {
                net.apply(h.pre(1),fresh,std::clamp(e-bite[j],1,32767),limit);
            }
            bool applied=false;
            for (int k=0;k<net.size();++k) {
                const unsigned bit=1u<<k;
                const bool target=m.targets&bit,extra=m.masked()&bit;
                const int v=net.h[k];
                if (m.unreachable&bit) assert(!v);
                if (target) assert(v==std::clamp(net.units[k].sense*delta,-limit,limit));
                const bool remove=code==quiet_all || (code==quiet_old && (m.old&bit))
                    || (code==quiet_masked && extra) || (code==quiet_union && target)
                    || (code==keep_masked && !extra) || (code==keep_union && !target);
                const bool replace=drop || code==sham || (code>=two_only && code<=six_only)
                    || (code==truncate_masked && extra) || (code==truncate_union && target)
                    || (code==truncate_other && !target) || (omit && target);
                values[k]=remove ? 0 : replace ? fresh[k] : v;
                if (code==sham) assert(values[k]==v);
                applied|=remove || replace;
            }
            eligible+=applied;
            int* dest=scores+j*kActions;
            std::copy_n(dest,kActions,reference[j]);
            net.scores(values,z.env.gain,dest);
            different[j]=!std::equal(dest,dest+kActions,reference[j]);
            altered+=different[j];
            assert(!different[j] || applied);
        }
        Census::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        Rescore::after(z,tick);
        const int t=tick-entry_at+1;
        if (t==12288) balanced=z.live();
        if (z.live()<minimum) { minimum=z.live(); low_tick=t; }
        if (code==intact && (!z.live() || t==challenge || (t<=512 && t%64==0)
                    || t==1024 || t%2048==0)) sample(z,t);
    }
};

void examine(const Arena& source,const Census& parent,const Exposure& env,int shift,
             int mode,const std::string& path) {
    auto model=std::make_unique<Arena>(source);
    auto& z=*model;
    auto meter=std::make_unique<MaskedProbe>(z,parent,mode,env.rate,shift);
    auto& w=*meter;
    const auto mutation=z.w.header()[kMutationCount];
    const auto c=play(z,env,challenge,384,false,Test{},w);
    assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
    keep_state(z,path);
    std::cout<<"case "<<env.rate<<' '<<shift<<' '<<mode<<' '<<c.ticks<<' '<<c.decisions
             <<' '<<c.births<<' '<<w.q.paid<<' '<<c.risk<<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost;
    counts(z);
    std::cout<<' '<<w.balanced<<' '<<w.minimum<<' '<<w.low_tick<<' '<<w.newborns
             <<' '<<w.old<<' '<<w.masked<<' '<<w.both<<' '<<w.clipped<<' '<<w.eligible
             <<' '<<w.altered<<' '<<w.first<<' '<<w.before<<' '<<w.after_action<<std::endl;
}
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    const std::string dir=std::string(argv[1])+"/",bands=argv[2];
    assert(bands=="LHLLLLHHHLHLHLHLLHHLHHMM");
    constexpr unsigned seed=1166693269u;
    d4::configure({1351603191u,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(dir+"prefix");
    meter->pool=true;
    meter->mode=1;
    const Layout env(seed,true,true);
    Test probe;
    probe.inspect=true;
    for (int i=-4;i<24;++i) {
        const char band=i<0 ? 'M' : bands[i];
        meter->q={};
        const auto c=play(*model,env,i==-1 ? 1248 : i<0 ? span : 2048,
                          band=='L' ? 96 : band=='H' ? 192 : 144,true,probe,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
        if (i==-1 || i==23) keep_state(*model,dir+(i==-1 ? "settlement" : "entry"));
        std::cout<<"development "<<model->w.header()[kNextAbsoluteTick]<<' '<<band;
        counts(*model);
        std::cout<<'\n';
    }
    const auto stats=gate::stats;
    for (int rate:{8,16}) for (int offset:{0,16}) {
        const Exposure field(env,rate,offset);
        for (int code=0;code<settings;++code) {
            gate::stats=stats;
            examine(*model,*meter,field,offset,code,
                    dir+std::to_string(rate)+"-"+std::to_string(offset)+"-"+std::to_string(code));
        }
    }
    return std::cout.flush() ? 0 : 1;
}
