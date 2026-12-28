// Compiled in a disposable tree through run.py. The main in the included
// source is renamed only in the temporary copy.
#include "../world.cpp"
#include <array>
namespace {
#include "expression.hpp"
struct Relative : Spare {
    using Spare::Spare;
    Refs refs[kCapacity]{};
    bool relative{},transfer{};
    int twins[kCapacity]{}; // row + 1
    long appended{},passed{},conflicts{},moved{},limited{},nested{},shared{};
    long checks{},sampled{},sample_changed{},first_changed{},sample_diff{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        if (!relative) return;
        auto& dst=refs[j];
        dst={};
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=z.genes[j];
        twins[j]=0;
        for (int a:{0,1}) {
            const auto p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int which=(bits>>a)&1u;
            const int n=z.genes[p].copy[which].size;
            const int m=g.copy[a].size;
            for (int i=0;i<std::min(n,m);++i) {
                dst[a][i]=refs[p][which][i];
                passed+=dst[a][i]!=0;
            }
            if (frozen) {
                assert(n==m && dst[a]==refs[p][which]);
            } else if (n>0 && m==n+1 && g.copy[1-a].size<=n) {
                const auto rng=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
                assert(!twins[j]);
                twins[j]=1+int(high_product(rng.y,unsigned(n)));
                dst[a][n]=std::uint8_t(twins[j]);
                ++appended;
            }
        }
        const Wiring resolved(g,dst,transfer);
        if (twins[j]) check_append(g,dst,transfer,resolved,twins[j]-1);
        conflicts+=resolved.conflicts;
        moved+=resolved.moved;
        limited+=resolved.limited;
        nested+=resolved.nested;
        shared+=resolved.shared;
        resolved.install(z.net[j],g.size());
    }

    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        Spare::value(z,j,sites,key,action,bad);
        if (!relative) return;
        const auto& net=z.net[j];
        if (twins[j]) {
            assert(net.h.back()==net.h[twins[j]-1]);
            ++checks;
        }
        // Opposing calculation on the same recorded inputs, no payment change.
        // Transfer leaves the recurrence exactly untouched.
        if (!transfer) return;
        ++sampled;
        int other[kActions]{};
        const auto& g=z.genes[j];
        for (int i=0;i<net.size();++i) {
            const int s=sgn(net.h[i])*z.env.gain;
            for (int k=0;k<kActions;++k) other[k]+=g.get(motor(i,k))*s;
        }
        int fact[kActions];
        net.scores(net.h.data(),z.env.gain,fact);
        if (!std::equal(fact,fact+kActions,other)) {
            ++sample_diff;
            const int alt=controller_action(sites,j,memory::mask,key,0,other);
            if (alt!=action) {
                ++sample_changed;
                if (!first_changed)
                    first_changed=long(field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick]+1);
            }
        }
    }
    void withdraw(Arena& z) {
        assert(relative && transfer);
        transfer=false;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            auto& net=z.net[j];
            const auto& g=z.genes[j];
            for (int i=0;i<net.size();++i) for (int k=0;k<kActions;++k)
                net.units[i].out[k]=g.get(motor(i,k));
            Circuit check;
            Wiring(g,refs[j],false).install(check,g.size());
            int hidden[128];
            z.record[j].replay(check,limit,hidden,128);
            assert(std::equal(net.h.begin(),net.h.end(),hidden));
        }
    }
    void save(Arena& z,const std::string& path) {
        snapshot(z,path);
        auto* out=std::fopen((path+".ref").c_str(),"wbx");
        assert(out);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            put(out,z.w.ids()+j);
            for (const auto& side:refs[j]) put(out,side.data(),side.size());
        }
        if (std::fclose(out)) std::abort();
    }
};

void challenge(const Arena& source,const Relative& parent,const Habitat& env,int b,
               const std::string& path) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Relative>(parent);
    w->pool=false;
    w->frozen=true;
    w->q={};
    Test test;
    if (b==1) { test.replace=3; test.from=2; }
    if (b==2) w->withdraw(*z);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,14400,384,false,test,*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
        !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered}) std::cout<<','<<x;
    w->save(*z,path+"."+std::to_string(b));
}
}
int main(int argc,char** argv) {
    unsigned seed;
    int arm,control;
    if (argc!=2 || !(std::cin>>seed>>arm>>control) || arm<0 || arm>3 || (control && arm>1)) return 2;
    const std::string path=argv[1];
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto watcher=std::make_unique<Relative>(path);
    auto& w=*watcher;
    w.pool=true;
    w.relative=arm>=2;
    w.transfer=arm==3;
    w.mode=w.relative ? 0 : arm+1;
    Test test;
    test.inspect=true;
    long born=0,ticks=0,decisions=0,paid=0,growths=0,probes=0,changes=0,favors=0,avoids=0;
    long point=0,total_probes=0,total_changes=0,first_response=0;
    ReadingCounts c;
    std::cout<<seed<<','<<arm;
    for (int i=1;i<=24;++i) {
        w.q={};
        c=play(*z,env,2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        born+=c.births; ticks+=c.ticks; decisions+=c.decisions; paid+=w.q.paid;
        growths+=c.changes.additions;
        point+=c.changes.point_changes;
        total_probes+=c.probes;
        total_changes+=c.different;
        if (c.different && !first_response) first_response=i;
        if (i==1 || i==2) std::cout<<','<<c.active;
        if (i>=22) { probes+=c.probes; changes+=c.different; favors+=c.favors; avoids+=c.avoids; }
    }
    assert(w.donated==w.inherited+w.lost && born==long(z->w.header()[kBirthCount]));
    assert(!w.relative || w.appended==w.eligible);
    long carriers=0,marks=0,ref_agents=0,ref_count=0,cap=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        carriers+=w.family[j].any();
        for (const auto& side:w.family[j].side) marks+=side.count();
        const long before=ref_count;
        for (const auto& side:w.refs[j]) for (auto v:side) ref_count+=v!=0;
        ref_agents+=before!=ref_count;
        cap+=z->net[j].size()==6;
    }
    for (long a:{ticks,decisions,born,paid,growths,w.eligible,w.populated,w.placed,
                w.inherited,w.lost,w.twin_checks,w.first_mark,w.first_inherited,w.first_open,
                c.active,c.power,c.deep,probes,changes,carriers,marks,point,favors,avoids,
                total_probes,total_changes,first_response,ref_agents,ref_count,cap,w.appended,
                w.passed,w.conflicts,w.moved,w.limited,w.nested,w.shared,w.checks,w.sampled,
                w.sample_diff,w.sample_changed,w.first_changed}) std::cout<<','<<a;
    w.save(*z,path+".entry");
    for (int b=0;b<=1;++b) challenge(*z,w,env,b,path);
    if (w.transfer) challenge(*z,w,env,2,path);
    else if (control) trial(*z,w,env,2,path,marks);
    else std::cout<<",,,,,,";
    std::cout<<'\n';
    return std::cout.flush() ? 0 : 1;
}
