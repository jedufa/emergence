// Private build of the historical CPU route. One invocation never crosses a lost process.
#include "../../../experience/duplication/recurrence/experiment.cpp"
#include <bit>
#include <type_traits>

namespace {
constexpr int span=2400, blocks=24, challenge=14400;
struct Budget {
    long completed{}, ticks{}, decisions{}, births{}, paid{}, checks{};
    long normal_ticks{}, normal_decisions{}, normal_births{}, normal_paid{};
};

// The transfer order is the format. Only padding-free scalar/array records cross the
// boundary. All variable-length fields are bounded before allocation.
struct Transfer {
    FILE* file;
    bool read;
    template<class T> void data(T* p, std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T> &&
                      std::has_unique_object_representations_v<T> && !std::is_pointer_v<T>);
        if (!n) return;
        const auto count=read ? std::fread(p,sizeof(T),n,file) : std::fwrite(p,sizeof(T),n,file);
        assert(count==n);
    }
    template<class T> void one(T& x) { data(&x,1); }
    void one(bool& x) {
        unsigned char b=x;
        one(b);
        assert(b<=1);
        if (read) x=b;
    }
    template<class... T> void operator()(T&... v) { (one(v),...); }
    template<class V> void sequence(V& x,unsigned maximum) {
        unsigned n=x.size();
        one(n);
        assert(n<=maximum);
        if (read) x.resize(n);
        data(x.data(),n);
    }
};

void transfer(FILE* file,bool read,unsigned seed,int stage,Arena& z,Loop& w,Budget& b) {
    static_assert(std::endian::native==std::endian::little && sizeof(long)==8 && sizeof(int)==4);
    Transfer io{file,read};
    const std::array<unsigned,7> format{0x35435544,1,seed,unsigned(stage),span,blocks,challenge};
    auto version=format;
    io(version);
    assert(version==format);
    io(b,z.w.row,z.env,z.m);
    auto& t=z.tally;
    io(t.additions,t.deletions,t.point_changes,t.up_attempts,t.down_attempts,t.largest);
    io.sequence(z.by_id,300000);
    auto* head=z.w.header();
    assert(b.completed>=1 && b.completed<=blocks && head[kStatus]==0 &&
           head[kNextAbsoluteTick]==std::uint64_t(b.ticks+b.normal_ticks) &&
           head[kNextAgentId]==z.by_id.size() && head[kBirthCount]==std::uint64_t(b.births+b.normal_births));
    if (stage<4) {
        assert(z.live()>0 && !b.normal_ticks && b.ticks==b.completed*span);
        assert((stage==1 && b.completed>=2 && b.completed<=22) ||
               (stage==2 && b.completed==23) || (stage==3 && b.completed==24));
    }
    for (int j=0;j<kCapacity;++j) {
        auto& a=z.agents[j];
        auto& g=z.genes[j];
        auto& h=z.net[j].h;
        io(a.g,a.h,a.born,a.bred,z.record[j],g.silent);
        for (auto& side:g.copy) {
            io(side.size);
            assert(side.size>=0 && side.size<=6);
            if (read) side.bases.resize(length(side.size));
            assert(int(side.bases.size())==length(side.size));
            io.data(side.bases.data(),side.bases.size());
        }
        // The expressed units and edges are pure functions of both strands and the rule.
        if (read) z.net[j].express(g,false);
        io.sequence(h,6);
        if (z.w.alive(j)) {
            assert(int(h.size())==g.size() && z.by_id.at(z.w.ids()[j])==j);
            assert(z.record[j].age==field<std::uint16_t>(z.w.row,kAgeOffset)[j]);
            int v[128];
            z.record[j].replay(z.net[j],limit,v,128);
            assert(std::equal(h.begin(),h.end(),v));
        }
        auto& family=w.family[j];
        io(family.twin);
        for (auto& marks:family.side) {
            for (std::size_t i=0;i<marks.size();++i) {
                bool on=marks[i];
                io(on);
                if (read) marks[i]=on;
            }
        }
    }
    io(w.denom,w.pool,w.q,w.fee,w.expected,w.first_unit,w.first_deep,
       w.grand,w.two,w.Tracker::first,w.closed,w.mode,w.frozen,w.eligible,w.populated,w.placed,
       w.inherited,w.lost,w.twin_checks,w.donated,w.first_mark,w.first_inherited,w.first_open,
       w.audited_births,w.diagonals,w.checks,w.observations,w.older,w.before_delta,w.score_delta,
       w.action_delta,w.late,w.late_actions,w.first,w.no_loop_probes,w.positive,w.negative,w.gather_rest);
    io.sequence(w.example,4096);
    io(gate::duration,gate::stats,gate::before,gate::fee,gate::action,gate::ready,gate::amount,
       diagonal::enabled,diagonal::regime);
    assert(diagonal::enabled && !diagonal::regime && w.mode==1 && w.denom==128 && w.closed &&
           w.frozen==(stage==4) && w.pool!=w.frozen && gate::duration==span &&
           gate::stats.checked==b.decisions+b.normal_decisions && w.checks==b.checks);
}

// Record the next *real* decisions. Save the pre-transition UIDs because death
// and slot reuse can occur in the very tick being checked.
struct Witness : Loop {
    using Loop::Loop;
    std::string next;
    std::ofstream pedigree;
    std::uint64_t uid[kCapacity]{};
    unsigned draws[kCapacity]{};
    unsigned origin{};
    uint2 stream_key{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Loop::birth(z,j,e,key);
        const std::uint64_t ids[]{z.w.header()[kNextAbsoluteTick],std::uint64_t(j),
                                  e.agent_id,e.parent_a_id,e.parent_b_id};
        bytes(pedigree,ids,5);
    }
    void charge(Arena& z,uint2 key,int* scores) {
        if (!next.empty()) {
            stream_key=key;
            const auto tick=z.w.header()[kNextAbsoluteTick];
            const unsigned phase=tick%2;
            for (int j=0;j<kCapacity;++j) {
                uid[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
                if (!uid[j]) continue;
                const auto pos=z.w.positions()[j];
                const auto offset=counter_rng32({origin,1u},0x71d114u,pos,phase,0)&7u;
                draws[j]=counter_rng32({origin,1u},0x71d115u,pos,(tick/2+offset)/8,phase);
            }
        }
        Loop::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        Loop::after(z,tick);
        if (next.empty()) return;
        FILE* file=std::fopen(next.c_str(),"wbx");
        assert(file);
        Transfer out{file,false};
        out(tick,stream_key.x,stream_key.y);
        for (int j=0;j<kCapacity;++j) if (uid[j]) {
            assert(gate::action[j]>=0 && gate::action[j]<kActions);
            out(j,uid[j],draws[j],gate::action[j],gate::amount[j],gate::fee[j]);
        }
        assert(!std::fclose(file));
        next.clear();
    }
};
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const std::string path=std::string(argv[1])+"/";
    const unsigned seed=std::stoul(argv[2]);
    int stage=std::stoi(argv[3]);
    const bool stop=std::stoi(argv[4]);
    assert(stage>=0 && stage<=3 && (stop || !stage));
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto& z=*model;
    initialize(z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto meter=std::make_unique<Witness>(path+(stage ? ".unused" : ".prefix"));
    auto& w=*meter;
    w.origin=seed;
    w.pedigree.open(path+".parents"+std::to_string(stage),std::ios::binary);
    assert(w.pedigree);
    w.pool=true;
    w.mode=1;
    Budget b;
    auto save=[&](const std::string& kind) {
        w.pedigree.flush();
        assert(w.pedigree);
        FILE* file=std::fopen((path+kind+std::to_string(stage)).c_str(),"wbx");
        assert(file);
        transfer(file,false,seed,stage,z,w,b);
        assert(!std::fclose(file));
    };
    if (stage) {
        w.prefix.close();
        transfer(stdin,true,seed,stage,z,w,b);
        save(".loaded");
        w.next=path+".next"+std::to_string(stage);
    }
    Test test;
    test.inspect=true;
    while (b.completed<blocks) {
        w.q={};
        const auto c=play(z,env,span,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        ++b.completed;
        b.ticks+=c.ticks; b.decisions+=c.decisions; b.births+=c.births;
        b.paid+=w.q.paid; b.checks+=c.checks;
        if (!z.live() || b.completed<2) continue;
        int newborns=0,memory=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            if (z.w.events[kCapacity+j].event_kind==2) {
                assert(z.record[j].age==0 && z.w.events[kCapacity+j].agent_id==z.w.ids()[j]);
                ++newborns;
            }
            if (z.record[j].age<7) continue;
            const auto& net=z.net[j];
            bool active=false;
            for (int k=0;k<net.size();++k) active|=net.units[k].self && net.h[k];
            memory+=active;
        }
        if (b.completed<=22 && (stage || !newborns)) continue;
        ++stage;
        assert((stage==1 && newborns) || (stage==2 && memory) || stage==3);
        save(".state");
        std::ofstream meta(path+".join"+std::to_string(stage));
        meta<<b.ticks<<' '<<z.live()<<' '<<newborns<<' '<<memory<<'\n';
        meta.close();
        assert(meta);
        if (stop) {
            std::cout<<"ready "<<stage<<std::endl;
            (void)std::getchar();  // Supervisor seals the file, then sends SIGKILL.
            return 3;
        }
        w.next=path+".next"+std::to_string(stage);
    }
    assert((stage==3 && z.live()) || (!stage && !z.live()));
    keep_state(z,path+".entry");
    w.pool=false;
    w.frozen=true;
    w.q={};
    const auto mutation=z.w.header()[kMutationCount];
    const auto c=play(z,env,challenge,384,false,Test{},w);
    assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
    b.normal_ticks=c.ticks; b.normal_decisions=c.decisions; b.normal_births=c.births;
    b.normal_paid=w.q.paid;
    keep_state(z,path+".normal");
    stage=4;
    save(".state");
    std::cout<<"done";
    for (auto n:{b.ticks,b.decisions,b.births,b.paid,b.checks,b.normal_ticks,
                 b.normal_decisions,b.normal_births,b.normal_paid,c.active}) std::cout<<' '<<n;
    std::cout<<std::endl;
}
