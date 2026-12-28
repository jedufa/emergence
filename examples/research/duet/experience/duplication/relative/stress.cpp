// Synthetic CPU tests. stress.py renames the two existing main functions only
// in a disposable build. No evolutionary assignment or measured endpoint here.
#include "experiment.cpp"
#include <map>
#include <set>
#include <string>

#ifdef NDEBUG
#error "stress checks require assertions"
#endif
namespace stress {
using namespace draw;
using Vec=std::array<int,6>;
using Vote=std::array<int,7>;
using Input=std::array<int,7>;  // sensor followed by six densely indexed links
static_assert(kActions==7);
std::map<std::string,long> count;
std::uint64_t state=0x5df73d59fcd0fe0cULL;
unsigned pick_int(unsigned n) {
    // Deliberately independent of the simulator's draw schedule.
    state=state*6364136223846793005ULL+1442695040888963407ULL;
    return unsigned(state>>32)%n;
}
int direction(int v) { return v<0 ? -1 : (v>0 ? 1 : 0); }
constexpr int offset(int i) { return i*i+9*i; }

struct Sample {
    Pair g;
    Refs refs{};
    void fill(int a,int width) {
        auto& s=g.copy[a];
        s.reset(width);
        refs[a]={};
        for (auto& b:s.bases) b=Allele(int(pick_int(7))-3);
        for (int i=1;i<width;++i) refs[a][i]=std::uint8_t(pick_int(i+1));
    }
    void exchange() {
        std::swap(g.copy[0],g.copy[1]);
        std::swap(refs[0],refs[1]);
    }
    int allele_sum(int i,int local) const {
        int value=0;
        for (const auto& strand:g.copy)
            if (i<strand.size) value+=strand.bases.at(offset(i)+local);
        return value;
    }
};

// Resolve each input recursively, independently from the sparse implementation.
// An absent link or an absent allele contributes zero.
int coefficient(const Sample& p,int i,int channel) {
    if (channel>i) return 0;
    int x=p.allele_sum(i,channel==0 ? 0 : 7+2*channel);
    for (const auto& r:p.refs) if (r[i]) x+=coefficient(p,r[i]-1,channel);
    return direction(x);
}

struct Dense {
    int width;
    Input input_weights[6]{};
    Vote outputs[6]{};
    int conflicts=0, limited=0, moved=0, nested=0, shared=0;
    Dense(const Sample& p,bool transfer):width(p.g.size()) {
        for (int i=0;i<width;++i) {
            for (int c=0;c<=6;++c) input_weights[i][c]=coefficient(p,i,c);
            for (int k=0;k<7;++k) outputs[i][k]=p.allele_sum(i,k+2);
        }
        // Use sets to collapse identical references, and a unit-at-a-time
        // move bounded by the destination. C++ signed division is not used.
        std::set<int> used;
        for (int i=0;i<width;++i) {
            std::set<int> sources;
            for (const auto& side:p.refs) if (side[i]) sources.insert(side[i]-1);
            if (sources.size()>1) ++conflicts;
            if (sources.size()!=1) continue;
            const int src=*sources.begin();
            shared+=!used.insert(src).second;
            nested+=bool(p.refs[0][src] || p.refs[1][src]);
            if (!transfer) continue;
            for (int k=0;k<7;++k) {
                const int original=outputs[src][k], step=direction(original);
                int budget=std::abs(original);
                while (budget>=2 && std::abs(outputs[i][k]+step)<=6) {
                    outputs[i][k]+=step;
                    outputs[src][k]-=step;
                    budget-=2;
                }
                limited+=budget>=2;
                moved+=original!=outputs[src][k];
            }
        }
        for (int k=0;k<7;++k) {
            int before=0,after=0,old_mass=0,new_mass=0;
            for (int i=0;i<width;++i) {
                int old=p.allele_sum(i,k+2), now=outputs[i][k];
                assert(std::abs(now)<=6);
                before+=old; after+=now;
                old_mass+=std::abs(old); new_mass+=std::abs(now);
            }
            assert(before==after && new_mass<=old_mass);
        }
    }

    int depth() const {
        Vec depth{};
        int result=0;
        for (int i=0;i<width;++i) {
            depth[i]=input_weights[i][0]!=0;
            for (int j=0;j<i;++j) if (input_weights[i][j+1] && depth[j])
                depth[i]=std::max(depth[i],depth[j]+1);
            for (int k=1;k<7;++k) if (outputs[i][k]!=outputs[i][0])
                result=std::max(result,depth[i]);
        }
        return result;
    }
    Vec update(const Vec& prev,int x,int bound) const {
        Vec next{};
        for (int i=0;i<width;++i) {
            int sum=x*input_weights[i][0];
            for (int j=0;j<width;++j) sum+=prev[j]*input_weights[i][j+1];
            next[i]=std::max(-bound,std::min(bound,sum));
        }
        return next;
    }
    Vote scores(const Vec& h) const {
        Vote v{};
        for (int k=0;k<7;++k) for (int i=0;i<width;++i)
            v[k]+=96*outputs[i][k]*direction(h[i]);
        return v;
    }
    void compare(const Circuit& net) const {
        assert(net.size()==width && net.depth()==depth());
        int edges=0;
        for (int i=0;i<width;++i) {
            const auto& u=net.units.at(i);
            assert(u.sense==input_weights[i][0] && u.out==outputs[i] && u.begin==edges);
            for (int j=0;j<i;++j) if (input_weights[i][j+1]) {
                const auto& edge=net.edges.at(edges++);
                assert(edge.from==j && edge.weight==input_weights[i][j+1]);
            }
            assert(u.end==edges);
        }
        assert(edges==int(net.edges.size()));
    }
};

Vote score(const Circuit& c) {
    Vote out{};
    c.scores(c.h.data(),96,out.data());
    return out;
}
Circuit install(const Sample& p,bool transfer) {
    Circuit net;
    Wiring(p.g,p.refs,transfer).install(net,p.g.size());
    return net;
}
void exercise(const Sample& p,bool transfer) {
    const Dense oracle(p,transfer);
    const Wiring wiring(p.g,p.refs,transfer);
    assert(wiring.conflicts==oracle.conflicts && wiring.moved==oracle.moved &&
           wiring.nested==oracle.nested && wiring.limited==oracle.limited &&
           wiring.shared==oracle.shared);
    ++count["dense_cases"];
    count["conflicting_rows"]+=oracle.conflicts;
    count["nested_rows"]+=oracle.nested;
    count["shared_source_rows"]+=oracle.shared;
    count["limited_transfers"]+=oracle.limited;
    count["nonzero_transfers"]+=oracle.moved;
    Sample swapped=p;
    swapped.exchange();
    oracle.compare(install(swapped,transfer));
    ++count["strand_swaps"];
    Circuit net;
    for (int bound:{1,1023}) {
        wiring.install(net,oracle.width);
        oracle.compare(net);
        Vec hidden{};
        growth::Trace trace;
        assert(score(net)==oracle.scores(hidden));
        for (int x:{0,1,-1,1023,32767,21,21,20,22,2,-32767,1024,30}) {
            hidden=oracle.update(hidden,x,bound);
            net.step(x,bound);
            trace.push(x);
            Vec replay{};
            trace.replay(net,bound,replay.data(),128);
            assert(std::equal(net.h.begin(),net.h.end(),hidden.begin()) && replay==hidden);
            assert(score(net)==oracle.scores(hidden));
            ++count["dense_updates"];
        }
    }
}

void append(const Sample& old,int side,int t,bool transfer) {
    const int n=old.g.size();
    assert(n>=1 && n<6 && old.g.copy[side].size==n && t<n);
    Sample next=old;
    next.g.copy[side].edit(n+1);
    next.refs[side][n]=std::uint8_t(t+1);
    const Wiring w(next.g,next.refs,transfer);
    check_append(next.g,next.refs,transfer,w,t);
    Circuit before=install(old,transfer), after=install(next,transfer);
    Dense(next,transfer).compare(after);
    for (int x:{1,30,18,0,1023,-32767,1024,1,16,31}) {
        before.step(x,1023); after.step(x,1023);
        assert(after.h[n]==after.h[t] && score(after)==score(before));
        assert(std::equal(before.h.begin(),before.h.end(),after.h.begin()));
    }
    next.g.copy[side].edit(n);
    next.refs[side][n]=0;
    assert(next.refs==old.refs && next.g.copy[side].bases==old.g.copy[side].bases);
    Dense(old,transfer).compare(install(next,transfer));
    ++count["neutral_appends_and_deletions"];
}

void composition() {
    for (int a=0;a<=6;++a) for (int b=0;b<=6;++b) {
        ++count["width_pairs"];
        for (int trial=0;trial<48;++trial) {
            Sample p;
            p.fill(0,a);
            for (int mate=0;mate<2;++mate) {
                p.fill(1,b);
                if (mate) ++count["new_partners"];
                for (bool transfer:{false,true}) {
                    exercise(p,transfer);
                    if (a>=b && a<6) for (int t=0;t<a;++t) append(p,0,t,transfer);
                    if (b>=a && b<6) for (int t=0;t<b;++t) append(p,1,t,transfer);
                }
            }
        }
    }
    // A chain with both a shared source and two conflicting references.
    Sample p;
    p.fill(0,6); p.fill(1,6);
    p.refs[0]={0,1,1,2,2,4};
    p.refs[1]={0,1,1,2,3,4};
    exercise(p,true);
    // Exhaust both signed motor sums and all ternary state signs for a
    // single source/target pair. Equal references must transfer only once.
    for (int source=-6;source<=6;++source) for (int target=-6;target<=6;++target) {
        p.g.reset(2);
        p.refs={};
        for (int i=0;i<2;++i) p.refs[i][1]=1;
        for (int j=0;j<2;++j) {
            const int value=j ? target : source;
            const int a=std::clamp(value,-3,3);
            p.g.copy[0].bases[offset(j)+2]=Allele(a);
            p.g.copy[1].bases[offset(j)+2]=Allele(value-a);
        }
        const Dense oracle(p,true);
        Circuit net=install(p,true);
        oracle.compare(net);
        for (int x:{-1,0,1}) for (int y:{-1,0,1}) {
            net.h={x,y};
            assert(score(net)==oracle.scores(Vec{x,y}));
            ++count["two_row_signed_cases"];
        }
    }
}

// Reuse three living slots as a fixture for actual Arena::arrive and
// Relative::birth. The artificially forced events do not advance a world.
void births(const char* path) {
    auto z=create(3957669562u,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    z->reset();
    auto w=std::make_unique<Relative>(path);
    w->relative=true;
    auto* e=field<std::int16_t>(z->w.row,kEnergyOffset);
    for (int p:{0,1}) { gate::action[p]=0; gate::ready[p]=60; e[p]=45; }
    e[2]=30;
    z->w.header()[kNextAbsoluteTick]=1;
    LifecycleEventRow event{};
    event.parent_a_id=z->w.ids()[0]; event.parent_b_id=z->w.ids()[1];
    event.agent_id=z->w.ids()[2]; event.event_kind=2;
    for (int test=0;test<4096;++test) {
        const uint2 key{unsigned(test+1),unsigned(88891+test*13)};
        const auto bits=counter_rng32(key,0x71cf02u,event.agent_id,0,0);
        const int law=test%4;  // frozen, grow all, shrink all, normal
        w->frozen=law==0;
        w->transfer=bool((test/4)%2);
        z->rule.grow=law==1 ? 1024 : law==3 ? 24 : 0;
        z->rule.shrink=law==2 ? 1024 : law==3 ? 24 : 0;
        z->rule.point=law==3 ? 8 : 0;
        Sample parents[2];
        for (int p:{0,1}) {
            auto& m=parents[p];
            for (int copy:{0,1}) m.fill(copy,int(pick_int(7)));
            z->genes[p]=m.g;
            w->refs[p]=m.refs;
            z->net[p]=install(m,w->transfer);
        }
        Refs expected{};
        int old_width[2]{},chosen[2]{};
        for (int p:{0,1}) {
            chosen[p]=int((bits>>p)&1u);
            const auto& m=parents[p];
            old_width[p]=m.g.copy[chosen[p]].size;
            expected[p]=m.refs[chosen[p]];
        }
        z->arrive(2,event,key,!w->frozen);
        const auto& child=z->genes[2];
        int new_ref=0;
        for (int a:{0,1}) {
            const int n=old_width[a], m=child.copy[a].size;
            if (law==0) assert(m==n && child.copy[a].bases==parents[a].g.copy[chosen[a]].bases);
            if (law==1) assert(m==std::min(n+1,6));
            if (law==2) assert(m==std::max(n-1,0));
            if (m<n) {
                count["deleted_references"]+=expected[a][n-1]!=0;
                expected[a][n-1]=0;
            }
            if (m>n && n>0 && child.copy[1-a].size<m) {
                const auto draw=counter_rng4x32(key,0x71d101u,event.agent_id,a,0);
                new_ref=int((std::uint64_t(draw.y)*unsigned(n))>>32)+1;
                expected[a][n]=std::uint8_t(new_ref);
                ++count["created_references"];
            }
        }
        if (child.copy[0].size>old_width[0] && child.copy[1].size>old_width[1])
            ++count["simultaneous_growth"];
        // Poison reused slots to expose a failure to initialize either side.
        for (auto& side:w->refs[2]) side.fill(255);
        w->twins[2]=-1;
        w->birth(*z,2,event,key);
        assert(w->refs[2]==expected && w->twins[2]==new_ref);
        Sample observed;
        observed.g=child; observed.refs=expected;
        Dense(observed,w->transfer).compare(z->net[2]);
        ++count["synthetic_births"];
        count["frozen_births"]+=w->frozen;
        if (w->transfer && test%31==0) {
            auto& history=z->record[2];
            history={};
            for (int x:{12,21,29,30,17,31,16,7}) {
                history.push(x); z->net[2].step(x,1023);
            }
            const auto prior=z->net[2].h;
            w->withdraw(*z);
            assert(!w->transfer && z->net[2].h==prior && w->refs[2]==expected);
            Dense(observed,false).compare(z->net[2]);
            ++count["withdrawals"];
        }
        z->record[2]={};
    }
    assert(w->appended==w->eligible && w->appended==count.at("created_references"));
    assert(w->audited_births==count.at("frozen_births"));
}
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    stress::composition();
    stress::births(argv[1]);
    for (const auto& [key,number]:stress::count) {
        assert(number>0);
        std::cout<<key<<' '<<number<<'\n';
    }
    return std::cout.flush() ? 0 : 1;
}
