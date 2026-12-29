// One process per assignment. Keep the historical lifecycle, private input,
// six-row rule, mating window and developmental/challenge transition intact.
#include "observe.hpp"
#include "layout.hpp"
#include <charconv>
#include <string_view>

namespace {
constexpr unsigned default_challenge_risk=384;
static_assert(blocks==24 && span==2400);
using Development = std::array<unsigned,blocks>;
constexpr auto default_development=[] {
    Development values{};
    values.fill(144);
    return values;
}();

bool read_risk(std::string_view arg,unsigned& risk) {
    const auto end=arg.data()+arg.size();
    const auto parsed=std::from_chars(arg.data(),end,risk);
    return parsed.ec==std::errc{} && parsed.ptr==end && risk<=1024;
}

void snapshot_d4(FILE* file, bool read, unsigned seed, int stage,
                 Arena& z, Census& w, Budget& b, unsigned layout, unsigned rate,
                 unsigned risk=default_challenge_risk,
                 const Development& development=default_development) {
    Transfer io{file,read};
    const auto c=d4::current;
    // Keep v1 through v3 byte-identical. A v4 save binds all future blocks.
    const unsigned version=development!=default_development ? 4u :
                           risk!=default_challenge_risk ? 3u : layout ? 2u : 1u;
    const std::array<unsigned,6> expected{0xd4000001u,version,c.field,c.regen,c.hidden,c.period};
    auto received=expected;
    io(received);
    assert(expected==received);
    if (version>=2) {
        std::array<unsigned,2> options{layout,rate};
        io(options);
        assert(options[0]==layout && options[1]==rate);
    }
    if (version>=3) {
        unsigned threshold=risk;
        io(threshold);
        assert(threshold==risk);
    }
    if (version==4) {
        auto thresholds=development;
        io(thresholds);
        assert(thresholds==development);
    }
    transfer(file,read,seed,stage,z,w,b);
    io(w.m,w.history);
    if (read) assert(std::fgetc(file)==EOF && !std::ferror(file));
    assert(std::accumulate(std::begin(w.m.actions),std::end(w.m.actions),0L)==gate::stats.checked);
    assert(w.m.good+w.m.bad+w.m.empty==w.m.actions[5]);
}

void report(const Census& w,const Budget& b,int active) {
    auto& m=w.m;
    auto item=[](const char* name,long n){std::cout<<name<<' '<<n<<'\n';};
    item("ticks",b.ticks+b.normal_ticks);
    item("active",active);
    item("births",b.births+b.normal_births);
    item("decisions",b.decisions+b.normal_decisions);
    item("paid",b.paid+b.normal_paid);
    item("challenge_ticks",b.normal_ticks);
    item("challenge_births",b.normal_births);
    item("sampled",b.checks);
    item("lag7_changes",w.action_delta);
    item("rest",m.actions[0]);
    for (int i=1;i<=4;++i) std::cout<<"move"<<i<<' '<<m.actions[i]<<'\n';
    item("gathers",m.actions[5]);
    item("attack_attempts",m.actions[6]);
#define METRIC(x) item(#x,m.x)
    METRIC(earned); METRIC(lost); METRIC(empty); METRIC(risk); METRIC(good); METRIC(bad);
    METRIC(revisits); METRIC(returns); METRIC(returning_yield); METRIC(repeated_yield);
    METRIC(sites); METRIC(relocated); METRIC(gathers_after_good); METRIC(after_good);
    METRIC(gathers_after_bad); METRIC(after_bad); METRIC(probes); METRIC(different);
    METRIC(favors); METRIC(avoids); METRIC(at2400); METRIC(at4800);
    METRIC(entry_active); METRIC(entry_units); METRIC(entry_loops);
    METRIC(memory_changes); METRIC(gather_rest_changes); METRIC(immediate_gain);
    METRIC(immediate_loss); METRIC(max_depth); METRIC(max_active); METRIC(births_with_memory);
    METRIC(first_memory); METRIC(low_stock); METRIC(negative_experiences); METRIC(alterations);
#undef METRIC
}
}

int main(int argc,char** argv) {
    if (argc!=8 && argc!=10 && argc!=11 && argc!=11+blocks) return 2;
    const std::string root=std::string(argv[1])+"/";
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]),resume=std::stoi(argv[6]),branch=std::stoi(argv[7]);
    const unsigned period=std::stoul(argv[5]);
    const unsigned layout=argc>=10 ? std::stoul(argv[8]) : 0;
    const unsigned rate=argc>=10 ? std::stoul(argv[9]) : 8;
    unsigned risk=default_challenge_risk;
    if (argc>=11 && !read_risk(argv[10],risk)) return 2;
    auto development=default_development;
    if (argc==11+blocks)
        for (int i=0;i<blocks;++i)
            if (!read_risk(argv[11+i],development[i])) return 2;
    assert(layout<4 && (!layout || (arm&2)) && (layout>=2 || rate==8));
    assert(arm>=0 && arm<4 && (resume==0 || resume==1 || resume==3));
    assert(!branch || (resume==3 && (branch==1 || branch==2)));
    d4::configure({field_key,bool(arm&1),bool(arm&2),period});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto& z=*model;
    initialize(z,seed,true);
    auto meter=std::make_unique<Census>(root+(resume ? "unused" : "prefix"));
    auto& w=*meter;
    w.pool=true;
    w.mode=1;
    Budget b;
    auto save=[&](int stage) {
        FILE* file=std::fopen((root+"state"+std::to_string(stage)).c_str(),"wbx");
        assert(file);
        snapshot_d4(file,false,seed,stage,z,w,b,layout,rate,risk,development);
        assert(!std::fclose(file));
        // Announce a closed native image while the simulation is running.
        if (argc>=10 && stage!=4) std::cout<<"join "<<stage<<std::endl;
    };
    if (resume) {
        w.prefix.close();
        snapshot_d4(stdin,true,seed,resume,z,w,b,layout,rate,risk,development);
        save(resume);
    }
    auto evolve=[&](auto& env) {
        Test audit;
        audit.inspect=true;
        while (b.completed<blocks) {
            w.q={};
            const auto c=play(z,env,span,int(development[b.completed]),true,audit,w);
            w.collect(c);
            assert(c.checks==w.q.audited && w.closed);
            ++b.completed;
            b.ticks+=c.ticks; b.decisions+=c.decisions; b.births+=c.births;
            b.paid+=w.q.paid; b.checks+=c.checks;
            if (b.completed==1) w.m.at2400=c.active;
            if (b.completed==2) {
                w.m.at4800=c.active;
                if (z.live()) save(1);
            }
            if (b.completed==blocks) {
                w.m.entry_active=c.active;
                w.m.entry_units=c.power;
                for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
                    for (auto u:z.net[j].units) w.m.entry_loops+=u.self!=0;
                if (z.live()) save(3);
            }
        }
        keep_state(z,root+"entry");
        w.pool=false;
        w.frozen=true;
        w.q={};
        const auto mutation=z.w.header()[kMutationCount];
        Test test;
        if (branch==1) { test.replace=3; test.from=2; }
        if (branch==2) diagonal::regime=1;
        const auto c=play(z,env,challenge,int(risk),false,test,w);
        diagonal::regime=0;
        w.collect(c);
        assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
        b.normal_ticks=c.ticks; b.normal_decisions=c.decisions; b.normal_births=c.births;
        b.normal_paid=w.q.paid;
        keep_state(z,root+"normal");
        save(4);
        report(w,b,z.live());
        return std::cout.flush() ? 0 : 1;
    };
    if (!layout) {
        d4::Environment env(seed);
        return evolve(env);
    }
    Layout env(seed,layout&1,layout&2,rate,false);
    return evolve(env);
}
