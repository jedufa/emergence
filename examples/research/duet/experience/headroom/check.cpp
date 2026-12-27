// Isolate inheritance, movement of output coefficients, and cue phase.
#define HEADROOM_SYNTHETIC
#include "lineage.cpp"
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
    if (argc==3) fixture(argv[1],argv[2]);
}
