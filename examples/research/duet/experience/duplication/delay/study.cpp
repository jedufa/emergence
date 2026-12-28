#include "../feedback/experiment.cpp"

namespace {
#include "inherit.hpp"
#include "replay.hpp"

struct Monitor : Sense {
    using Sense::Sense;
    int arm{},target{},intervention{}; // 0 intact, 1 replace, 2 flatten
    Clock clock[kCapacity]{};
    Flow flow{};
    long extra_ticks{},samples{},changed{},timing{},both{};

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Sense::birth(z,j,e,key);
        assert(z.record[j].age==0);
        if (!arm) return;
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=z.genes[j];
        auto& child=clock[j];
        int edit[2],before[2]{};
        for (int a:{0,1}) {
            const int p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int c=(bits>>a)&1u;
            assert(j!=p);
            const auto& source=clock[p].side[c];
            edit[a]=flow.pass(child.side[a],source,z.genes[p].copy[c],
                              g.copy[a],frozen,key,e.agent_id,a);
            if (edit[a]>=0) before[a]=source[edit[a]];
        }
        // One-edit reversals count only edits changing the expressed delay.
        for (int a:{0,1}) if (edit[a]>=0) {
            const auto k=edit[a];
            auto& allele=child.side[a][k];
            const int active=child.resolve(g,k),now=allele;
            allele=before[a];
            flow.expressed+=child.resolve(g,k)!=active;
            allele=now;
        }
        const int src=family[j].twin;
        if (src>=0) {
            const int n=g.size()-1;
            const int a=g.copy[0].size>n ? 0 : 1;
            auto copy=[&](int dest,int original) {
                child.side[a][dest]=child.resolve(g,original);
                assert(!child.side[a][dest] || g.copy[a].read(dest));
            };
            copy(input(n),input(src));
            if (extra::law) copy(rank(n),rank(src));
            for (int k=0;k<src;++k) copy(link(n,k),link(src,k));
        }
        child.install(g,z.net[j],arm==2);
        for (auto x:z.net[j].h) assert(!x);
    }

    void charge(Arena& z,uint2 key,int* scores) {
        Watch::charge(z,key,scores);
        if (arm) for (int j=0;j<kCapacity;++j)
            if (z.w.alive(j)) extra_ticks+=z.net[j].slots;
    }

    void score(const Arena& z,int j,int* dest,ReadingCounts& c) const {
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        if ((intervention==1 && h.age>=target && net.size()) ||
            (intervention==2 && net.enabled && net.slots)) {
            int values[6],orig[kActions];
            replay(net,h,values,intervention==1 ? target : 0,intervention==2);
            net.scores(values,z.env.gain,dest);
            net.scores(net.h.data(),z.env.gain,orig);
            c.altered+=!std::equal(dest,dest+kActions,orig);
        } else net.scores(net.h.data(),z.env.gain,dest);
    }

    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        assert(!intervention);
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        const auto tick=field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick];
        const int twin=family[j].twin;
        if (twin>=0) assert(net.h[twin]==net.h.back());
        int actual[6],scores[kActions];
        replay(net,h,actual);
        assert(std::equal(net.h.begin(),net.h.end(),actual));
        ++q.audited;
        if (tick<(frozen ? 68400u : 50400u)) return;
        ++samples;
        auto different=[&](int cut,bool flat) {
            int values[6];
            replay(net,h,values,cut,flat);
            net.scores(values,z.env.gain,scores);
            return controller_action(sites,j,memory::mask,key,0,scores)!=action;
        };
        const bool a=h.age>=target && different(target,false);
        const bool b=net.enabled && net.slots && different(0,true);
        changed+=a;
        timing+=b;
        both+=a && b;
    }
    // The opening meter verifies intake in the live kernel. This audit
    // compares winning actions, without using Bill's two-row intake probe.
    void realized(int j,int x) const { assert(x==gate::amount[j]); }
};

void supplement(Arena& z,const Monitor& w,std::FILE* out) {
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        put(out,z.w.ids()+j);
        const auto& h=z.record[j];
        put(out,&h.age);
        for (int k=1;k<=std::min(h.age,18);++k) {
            const int values[]={h.back(k),h.aux_back(k)};
            put(out,values,2);
        }
        for (const auto& strand:w.clock[j].side) put(out,strand.data(),strand.size());
        for (const auto& pair:z.net[j].queue) put(out,pair,2);
    }
}

struct Endpoint {
    long active,ticks,decisions,births,paid,exposure,extra,altered;
    void print() const {
        for (long x:{active,ticks,decisions,births,paid,exposure,extra,altered})
            std::cout<<','<<x;
    }
};

#include "tests.hpp"
} // namespace

int main(int argc,char** argv) {
    if (argc==1) return selftest();
    unsigned seed,novel;
    int period,law,arm;
    if (argc!=2 || !(std::cin>>seed>>novel>>period>>law>>arm) ||
        period<2 || period>4 || (law && law!=3) || arm<0 || arm>2) return 2;
    const std::string path=argv[1];
    extra::law=law;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,period,limit,60);
    auto meter=std::make_unique<Monitor>(path);
    auto& w=*meter;
    w.arm=arm;
    w.mode=1;
    w.pool=true;
    w.target=period+!law;
    Test audit;
    audit.inspect=true;
    ReadingCounts c;
    long births=0,ticks=0,decisions=0;
    std::cout<<seed;
    for (int i=1;i<=24;++i) {
        c=play(*z,env,2400,144,true,audit,w);
        births+=c.births;
        ticks+=c.ticks;
        decisions+=c.decisions;
        if (i<=2) std::cout<<','<<c.active;
    }
    Census entry;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) entry.add(z->net[j],w.target);
    const auto& f=w.flow;
    assert(births==long(z->w.header()[kBirthCount]) && w.closed);
    assert(f.opportunities==(arm ? 2*births : 0) && w.q.paid==w.q.billed);
    for (long x:{ticks,decisions,births,w.q.paid,w.q.exposure,w.extra_ticks,
         f.opportunities,f.proposals,f.eligible,f.edits,f.expressed,f.inherited,c.active,
         c.power,entry.slots,entry.carriers,entry.paths,entry.responsive,
         w.samples,w.changed,w.timing,w.both}) std::cout<<','<<x;
    snapshot(*z,path+".entry");
    auto* out=std::fopen((path+".memory").c_str(),"wbx");
    assert(out);
    supplement(*z,w,out);
    Endpoint results[5]{};
    for (int b=0;b<5;++b) {
        auto world=std::make_unique<Arena>(*z);
        auto m=std::make_unique<Monitor>(w);
        m->q={};
        m->pool=false;
        m->frozen=true;
        m->samples=m->changed=m->timing=m->both=m->extra_ticks=0;
        m->intervention=b==1 ? 1 : (b==2 || b==4 ? 2 : 0);
        const Habitat field(b<3 ? seed : novel,interleaved,period,limit,60);
        const auto count=world->w.header()[kMutationCount];
        auto r=play(*world,field,14400,384,false,b ? Test{} : audit,*m);
        assert(count==world->w.header()[kMutationCount] && !r.changes.point_changes &&
               !r.changes.up_attempts && !r.changes.down_attempts && r.births==m->audited_births &&
               m->flow.opportunities==f.opportunities && m->q.paid==m->q.billed);
        if (!b) {
            long retained=0;
            for (int j=0;j<kCapacity;++j)
                if (world->w.alive(j)) retained+=world->net[j].slots>0;
            for (long x:{m->samples,m->changed,m->timing,retained}) std::cout<<','<<x;
        }
        results[b]={r.active,r.ticks,r.decisions,r.births,m->q.paid,m->q.exposure,
                    m->extra_ticks,r.altered};
        snapshot(*world,path+"."+std::to_string(b));
        supplement(*world,*m,out);
    }
    if (std::fclose(out)) std::abort();
    for (auto r:results) r.print();
    std::cout<<'\n';
    return std::cout.flush() ? 0 : 1;
}
