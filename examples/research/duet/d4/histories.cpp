#include "observe.hpp"
#define main reference_main
#include "world.cpp"
#undef main

namespace {
constexpr int settled=2*span, entry=blocks*span;
static_assert(entry-settled==55*16*60 && challenge==225*64);
enum Map { fixed, walk, stride, front, remap };

struct Geography : d4::Environment {
    Map map;
    explicit Geography(unsigned origin,Map m):Environment(origin),map(m) {}

    int address(int site,std::uint64_t t) const {
        const int row=site/64, column=site%32/2;
        if (t<settled || map==fixed) return site;
        if (map==remap) {
            assert(t>=entry);
            const auto v=counter_rng4x32({d4::current.field,1u},0xd4000002u,0,(t-entry)/64,0);
            const unsigned p=((v.x|1u)*unsigned(row*16+column)+v.y)&255u;
            return 64*(p/16)+2*(p%16)+(site&33);
        }
        int dx;
        if (map==front) {
            assert(t>=entry);
            // Row zero first advances at tick 4. Row 15 follows at tick 64.
            dx=(int((t-entry)/4)+15-row)/16;
        } else {
            assert(t<entry);
            dx=(map==walk ? 1 : 7)*int((t-settled)/60);
        }
        return site/32*32+(site+2*dx)%32;
    }
    bool spoiled(int site,std::uint64_t t,int risk) const {
        return Environment::spoiled(address(site,t),t,risk);
    }
    void verify() const {
        // Every layout is a permutation of all 256 whole patches.
        const int first=map==walk || map==stride ? settled : entry;
        const int step=first==settled ? 60 : (map==front ? 4 : 64);
        const int stop=first==settled ? settled+16*60 : entry+challenge;
        int visits[256]{};
        for (int t=first;t<stop;t+=step) {
            bool seen[256]{};
            for (int p=0;p<256;++p) {
                const int site=64*(p/16)+2*(p%16);
                const int other=address(site,t);
                const int q=16*(other/64)+other%32/2;
                assert(other>=0 && other<kSites && !(other&33) && !seen[q]);
                seen[q]=true;
                if (first==settled && p%16==0) ++visits[q];
            }
        }
        if (first==settled) for (int k:visits) assert(k==1);
    }
};

void test_copy(Arena& src,Census& parent,unsigned seed,Map test,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Census>(parent);
    w->pool=false;
    w->frozen=true;
    w->q={};
    const auto mutation=z->w.header()[kMutationCount];
    const Geography env(seed,test);
    env.verify();
    const auto c=play(*z,env,challenge,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(test));
    std::cout<<int(test)<<','<<c.ticks<<','<<c.active<<','<<c.decisions<<','<<c.births
             <<','<<c.risk<<','<<c.gathers<<','<<c.earned<<','<<c.lost<<','<<w->q.paid<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int history=std::stoi(argv[4]);
    assert(history>=fixed && history<=stride);
    const std::string root=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(root+"prefix");
    auto& w=*meter;
    auto& z=*model;
    w.pool=true;
    w.mode=1;
    Budget b;
    Test audit;
    audit.inspect=true;
    const Geography env(seed,Map(history));
    env.verify();
    for (int i=1;i<=blocks;++i) {
        w.q={};
        const auto c=play(z,env,span,144,true,audit,w);
        w.collect(c);
        assert(c.checks==w.q.audited && w.closed);
        ++b.completed;
        b.ticks+=c.ticks; b.decisions+=c.decisions; b.births+=c.births;
        b.paid+=w.q.paid; b.checks+=c.checks;
        if (i==1) w.m.at2400=c.active;
        if (i==2) {
            assert(c.active);
            w.m.at4800=c.active;
            auto* file=std::fopen((root+"state1").c_str(),"wbx");
            assert(file);
            snapshot_d4(file,false,seed,1,z,w,b);
            assert(!std::fclose(file));
        }
    }
    keep_state(z,root+"entry");
    std::cout<<-1<<','<<b.ticks<<','<<z.live()<<','<<b.decisions<<','<<b.births<<','
             <<w.m.risk<<','<<w.m.actions[5]<<','<<w.m.earned<<','<<w.m.lost<<','<<b.paid<<'\n';
    const auto original=gate::stats;
    if (z.live()) for (auto test:{fixed,front,remap}) {
        gate::stats=original;
        test_copy(z,w,seed,test,root);
    }
    return std::cout.flush() ? 0 : 1;
}
