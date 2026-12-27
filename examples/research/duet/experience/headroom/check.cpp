// Isolate inheritance, movement of output coefficients, and cue phase.
#define HEADROOM_SYNTHETIC
#include "lineage.cpp"
#include "register.hpp"
using namespace headroom;

namespace {
void mutation() {
    // At every possible width including zero a matched child receives
    // the same number of proposals. A nonempty blank strand changes
    // exactly one physical locus on a successful proposal.
    const auto key=make_uint2(123,456);
    for (unsigned child=1; child<=4096; ++child) {
        const int side=child&1;
        const int proposed=(counter_rng4x32(key,0x71d440u,child,side,0).x&1023u)<288;
        for (int n=0; n<=12; ++n) {
            Strand s;
            s.reset(n);
            Budget b{Growth::move};
            b.point(s,key,child,side);
            assert(b.proposals==proposed);
            assert(b.applied==int(proposed && n) && b.changed==b.applied);
            int edits=0;
            for (auto v:s.bases) {
                assert(abs(v)<=1);
                edits+=v!=0;
            }
            assert(edits==b.changed);
        }
    }
}

void propagation() {
    Pair g;
    g.reset(0);
    auto& strand=g.copy[0];
    strand.edit(1);
    assert(!connect(strand,0,Growth::move));
    strand.bases[input(0)]=-1;
    for (int k=0; k<kActions; ++k)
        strand.bases[motor(0,k)]=k-3;
    Circuit c;
    for (int n=1; n<=12; ++n) {
        c.express(g,false);
        assert(c.depth()==n);
        for (int t=1; t<=n+2; ++t) {
            c.step(t==1 ? -1 : 1,limit);
            int scores[kActions];
            c.scores(c.h.data(),96,scores);
            for (int k=0; k<kActions; ++k) {
                const int sign=t<n ? 0 : t==n ? 1 : -1;
                assert(scores[k]==sign*96*(k-3));
            }
        }
        if (n<12) {
            strand.edit(n+1);
            const auto before=strand;
            auto noop=before, linked=before;
            assert(!connect(noop,n,Growth::blank) && noop.bases==before.bases);
            assert(connect(linked,n,Growth::link_only));
            assert(connect(strand,n,Growth::move));
            assert(linked.read(link(n,n-1))==1 && strand.read(link(n,n-1))==1);
            for (int k=0; k<kActions; ++k) {
                assert(linked.read(motor(n,k))==0);
                assert(linked.read(motor(n-1,k))==k-3);
                assert(strand.read(motor(n,k))==k-3);
                assert(strand.read(motor(n-1,k))==0);
            }
            assert(std::equal(before.bases.begin(),before.bases.begin()+length(n),
                              linked.bases.begin()));
        }
    }
}

void selection() {
    Strand s;
    s.reset(5);
    for (int k=0; k<kActions; ++k) s.bases[motor(4,k)]=1;
    assert(candidate(s,5)==-1);
    s.bases[motor(0,0)]=1;
    s.bases[motor(2,2)]=-1;
    assert(candidate(s,5)==2);
    s.edit(6);
    assert(connect(s,5,Growth::move));
    assert(s.read(link(5,2))==1 && !s.read(link(5,4)));
    assert(s.read(motor(5,2))==-1 && !s.read(motor(2,2)));
    assert(s.read(motor(0,0))==1 && s.read(motor(4,4))==1);
}

void phase() {
    const Habitat env(123u,signal,7,limit,60);
    Trace h;
    int pos=0,neg=0;
    for (int t=0; t<256; ++t) {
        if (t>=7) {
            const auto adverse=env.spoiled(8,t,1024);
            assert(adverse==(h.back(7)==-1));
            assert(!env.spoiled(8,t,0));
            pos+=!adverse;
            neg+=adverse;
        }
        h.push(env.cue(8,t+32));
    }
    assert(pos && neg);
}
// Constructive upper bounds in ACCESS.md. Prescribed legal edits on a
// single strand, no inference about their probability or survival.
void minimum_routes() {
    for (int d=1; d<=12; ++d) for (int arm=0; arm<4; ++arm) {
        const auto mode=arm==2 ? Growth::move : arm==1 ? Growth::link_only : Growth::blank;
        Pair g;
        g.reset(0);
        auto& strand=g.copy[0];
        int edits=0,appended=0;
        auto point=[&](int address) {
            assert(address<length(strand.size) && !strand.read(address));
            strand.bases[address]=1;
            ++edits;
        };
        auto grow=[&]() {
            const int old=strand.size;
            strand.edit(old+1);
            appended+=connect(strand,old,mode);
        };
        grow();
        point(input(0));
        if (arm==2) point(motor(0,5));
        for (int i=1; i<d; ++i) {
            grow();
            if (arm<2) point(link(i,i-1));
        }
        if (arm!=2) point(motor(d-1,5));
        Circuit c;
        c.express(g,false);
        if (arm==3) shift(c,false);
        assert(c.depth()==d && edits==(arm<2 ? d+1 : 2));
        assert(appended==(arm==2 ? d-1 : 0));
        for (int word=0; word<4096; ++word) {
            std::fill(c.h.begin(),c.h.end(),0);
            for (int i=11; i>=0; --i) c.step((word>>i)&1 ? 1 : -1,limit);
            int scores[kActions];
            c.scores(c.h.data(),96,scores);
            const int value=(word>>(d-1))&1 ? 96 : -96;
            for (int k=0; k<kActions; ++k)
                assert(scores[k]==(k==5 ? value : 0));
        }
    }
}

void register_fixture() {
    // All non-input and motor loci deliberately contain nonzero noise.
    // The circuit must nevertheless be a pure delay at every address.
    for (bool muted:{false,true}) for (int n=0; n<=12; ++n) {
        Pair g;
        g.reset(n);
        auto& strand=g.copy[0];
        std::fill(strand.bases.begin(),strand.bases.end(),-1);
        for (int i=0; i<n; ++i) for (int k=0; k<kActions; ++k)
            strand.bases[motor(i,k)]=(i+k)%7-3;
        for (int sensor:{-1,0,1}) {
            if (n) strand.bases[input(0)]=sensor;
            Circuit c;
            c.express(g,false);
            shift(c,muted);
            const int available=muted ? std::min(n,6) : n;
            assert(c.depth()==(sensor ? available : 0));
            assert(int(c.edges.size())==std::max(n-1,0));
            Trace h;
            for (int t=0; t<200; ++t) {
                const int next=t%5<=1 ? 1 : -1;
                c.step(next,limit);
                h.push(next);
                int scores[kActions];
                c.scores(c.h.data(),96,scores);
                for (int i=0; i<n; ++i)
                    assert(c.h[i]==(i<h.age ? sensor*h.back(i+1) : 0));
                for (int k=0; k<kActions; ++k) {
                    int expected=0;
                    for (int i=0; i<std::min(available,h.age); ++i)
                        expected+=sensor*h.back(i+1)*96*int(strand.read(motor(i,k)));
                    assert(scores[k]==expected);
                }
            }
        }
        // Every possible single edit, before and after losing the last row.
        for (int pos=0; pos<length(n); ++pos) {
            Strand child=strand;
            child.bases[pos]=0;
            if (strand.read(pos)==0) child.bases[pos]=1;
            for (int width:{n,n-1}) {
                child.edit(width);
                int expected=int(pos==input(0) && width);
                for (int i=0; i<width; ++i) if (!muted || i<6)
                    for (int k=0; k<kActions; ++k) expected+=pos==motor(i,k);
                assert(retained(strand,child,muted)==expected);
            }
        }
    }
    SiteAudit a;
    a.compare(0,0,6);
    a.compare(5,2,7);
    a.compare(0,5,-7); // +8
    a.compare(5,0,6);  // +5
    a.compare(0,5,4);  // -3
    a.compare(5,0,0);  // -1
    a.compare(0,5,1);  // zero
    assert(a.same_site==7 && a.switches==6 && a.other==1);
    assert(a.wins==2 && a.losses==2 && a.credit==13 && a.regret==4);
}

// Verify that the extra audit hooks change no decisions or data carried
// by descendants. This deliberately wired fixture is separate from all
// research origins. Exercise multiple windows and newborn slot reuse.
void observer_fixture() {
    struct Silent : Budget {
        bool muted;
        void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
            Budget::birth(w,slot,e,key);
            shift(w.net[slot],muted);
        }
    };
    const Habitat env(123u,signal,7,limit,60);
    for (bool muted:{false,true}) {
        auto z=std::make_unique<Arena>(123u,Rule{7,12,24,24,0,false,false,0},60,64);
        for (int j=0; j<kCapacity; ++j) if (z->w.alive(j)) {
            auto& g=z->genes[j];
            g.copy[0].bases[input(0)]=1;
            g.copy[0].bases[motor(6,5)]=2;
            z->net[j].express(g,false);
            shift(z->net[j],muted);
        }
        auto clean=std::make_unique<Arena>(*z);
        Sites sites;
        long born=0,probes=0,changed=0;
        for (int part=0; part<5; ++part) {
            Register tracked(sites,env,muted);
            Silent untracked{{Growth::blank},muted};
            Test inspect;
            inspect.inspect=true;
            const auto r=play(*z,env,57,336,true,inspect,tracked);
            const auto s=play(*clean,env,57,336,true,Test{},untracked);
            assert(!s.checks && !std::memcmp(z->w.row,clean->w.row,kStateBytes));
            assert(r.active==s.active && r.births==s.births && r.gathers==s.gathers);
            assert(tracked.changed==untracked.changed && tracked.audit.kept<=tracked.changed);
            assert(tracked.audit.switches<=r.different && tracked.audit.same_site<=r.probes);
            for (int j=0; j<kCapacity; ++j) if (z->w.alive(j)) {
                assert(z->net[j].h==clean->net[j].h);
                for (int side:{0,1})
                    assert(z->genes[j].copy[side].bases==clean->genes[j].copy[side].bases);
            }
            born+=r.births;
            probes+=tracked.audit.same_site;
            changed+=tracked.audit.switches;
        }
        assert(born && probes && bool(changed)==!muted);
    }
}

// Fixed pre-action fixture. No simulation or usable ancestry is assumed.
// Thirteen complete histories cover every width. The remaining records
// are short, to test that the fixed-age comparison excludes them.
void fixture(const char* raw_agents,const char* raw_actions) {
    auto z=std::make_unique<Arena>(123u,Rule{0,12,24,24,0,false,false,0},60,64);
    z->w.header()[kNextAbsoluteTick]=57600;
    Record log;
    for (int n=0; n<=12; ++n) {
        assert(z->w.alive(n));
        auto& genes=z->genes[n];
        auto& s=genes.copy[0];
        s.reset(n);
        z->w.ids()[n]=257+n;
        if (n) {
            s.bases[input(0)]=1;
            s.bases[motor(n-1,5)]=3;
            for (int i=1; i<n; ++i) s.bases[link(i,i-1)]=1;
            if (n>1) log.links[n][0].push_back({n-2,n-1,z->w.ids()[n],57588,0});
        }
        auto& net=z->net[n];
        net.express(genes,false);
        for (int i=0; i<12; ++i) {
            const int v=(n+i)%3 ? 1 : -1;
            net.step(v,limit);
            z->record[n].push(v);
        }
    }
    std::ofstream agents(raw_agents), actions(raw_actions,std::ios::binary);
    census(*z,log,agents,actions);
    assert(agents.flush() && actions.flush());
}
}

int main(int argc,char** argv) {
    mutation();
    propagation();
    selection();
    phase();
    register_fixture();
    minimum_routes();
    observer_fixture();
    if (argc==3) fixture(argv[1],argv[2]);
}
