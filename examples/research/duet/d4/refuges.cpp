// Diagnostic copies only. Never substitutes for, selects or modifies
// reference rows. Rebuild the parent and compare its full archived frames.
#include "observe.hpp"

namespace {
enum Trial { sham, lag3, reset6, latest, zero, displaced, ordered, permuted,
             ordered_latest, permuted_latest, trials };
constexpr const char* labels[]={"sham","lag3","reset6","latest","zero","displaced",
                                "ordered","permuted","ordered_latest","permuted_latest"};

struct Shift : d4::Environment {
    int trial;
    Shift(unsigned seed,int code):Environment(seed),trial(code) {}
    static int offset(int code,int block) {
        if (code==displaced) return 8;
        if (code==ordered || code==ordered_latest) return block%16;
        if (code==permuted || code==permuted_latest) return (7*block)%16;
        return 0;
    }
    bool spoiled(int site,std::uint64_t t,int risk) const {
        assert(t>=blocks*span && t<blocks*span+challenge && risk==384);
        const auto dx=2*offset(trial,(t-blocks*span)/64);
        return Environment::spoiled(site/32*32+(site+dx)%32,t,risk);
    }
    int check() const {
        const d4::Environment base(seed);
        int target=0;
        for (int i=0;i<kSites;++i) target+=base.spoiled(i,blocks*span,384);
        if (!d4::current.hidden) return -1;
        int visits[16]{};
        for (int b=0;b<challenge/64;++b) {
            ++visits[offset(trial,b)];
            int count=0;
            for (int i=0;i<kSites;++i) count+=spoiled(i,blocks*span+b*64,384);
            assert(count==target);
        }
        if (trial>=ordered)
            for (int k=0;k<16;++k) assert(visits[k]==14+(k==0));
        return target;
    }
};

void challenge_copy(const Arena& src,const Census& meter,unsigned seed,int trial,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Census>(meter);
    w->pool=false;
    w->frozen=true;
    w->q={};
    const auto m0=meter.m;
    const auto mutation=z->w.header()[kMutationCount];
    Shift env(seed,trial);
    const int hazard=env.check();
    Test probe;
    if (trial==lag3) { probe.replace=3; probe.from=2; }
    if (trial==reset6) diagonal::regime=1;
    if (trial==latest || trial==ordered_latest || trial==permuted_latest) {
        // keep=1 alone skips width-one recurrent controllers. Substituting
        // the newest observation with itself forces the same truncation at
        // every nonzero age, even when the circuit has a single row.
        probe.keep=1;
        probe.replace=probe.from=1;
    }
    if (trial==zero) probe.keep=0;
    const auto c=play(*z,env,challenge,384,false,probe,*w);
    diagonal::regime=0;
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+labels[trial]);
    std::cout<<labels[trial]<<','<<hazard<<','<<c.ticks<<','<<c.active<<','<<c.decisions
             <<','<<c.births<<','<<w->q.paid<<','<<c.risk<<','<<c.gathers<<','<<c.bad
             <<','<<c.good<<','<<c.earned<<','<<c.lost<<','<<c.altered
             <<','<<w->m.revisits-m0.revisits<<','<<w->m.returns-m0.returns
             <<','<<w->m.relocated-m0.relocated<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm>=0 && arm<4);
    const std::string path=std::string(argv[1])+"/";
    d4::configure({field_key,bool(arm&1),bool(arm&2),0});
    diagonal::enabled=true;
    gate::duration=span;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    auto w=std::make_unique<Census>(path+"prefix");
    w->pool=true;
    w->mode=1;
    Test audit;
    audit.inspect=true;
    for (int i=0;i<blocks;++i) {
        w->q={};
        const auto c=play(*z,d4::Environment(seed),span,144,true,audit,*w);
        assert(c.active && c.checks==w->q.audited);
        w->collect(c);
    }
    keep_state(*z,path+"entry");
    const auto original=gate::stats;
    for (int code=0;code<(d4::current.hidden ? int(trials) : int(displaced));++code) {
        gate::stats=original;
        challenge_copy(*z,*w,seed,code,path);
    }
    return std::cout.flush() ? 0 : 1;
}
