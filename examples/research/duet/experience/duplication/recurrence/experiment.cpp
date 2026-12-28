#include "../world.cpp"
#include <sstream>
namespace {
struct Loop : Spare {
    using Spare::Spare;
    long diagonals{},checks{},observations{},older{},before_delta{},score_delta{},action_delta{};
    long late{},late_actions{},first{},no_loop_probes{},positive{},negative{},gather_rest{};
    std::string example;
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        if (!diagonal::enabled || frozen) return;
        const int src=family[j].twin;
        if (src<0) return;
        auto& g=z.genes[j];
        const int n=g.size()-1;
        const int a=g.copy[0].size==n+1 ? 0 : 1;
        assert(g.copy[1-a].size<=n && g.get(link(n,n))==0);
        const int value=sgn(g.get(link(src,src)));
        g.copy[a].bases[link(n,n)]=Allele(value);
        diagonals+=value!=0;
        z.net[j].express(g,false);
        assert(z.net[j].units[n].self==z.net[j].units[src].self);
    }
    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        Spare::value(z,j,sites,key,action,bad);
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        const auto tick=field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick];
        const auto uid=field<std::uint64_t>(z.w.row,kAgentIdOffset)[j];
        int values[128],score[kActions],fact[kActions];
        h.replay(net,limit,values,128);
        assert(std::equal(net.h.begin(),net.h.end(),values));
        ++checks;
        if (h.age<7) return;
        ++observations;
        if (h.back(7)==h.back(6)) return;
        ++older;
        bool feedback=false;
        for (const auto& u:net.units) feedback|=u.self!=0;
        no_loop_probes+=!feedback;
        late+=tick>=50400;
        h.replay(net,limit,values,128,7,h.back(6));
        bool differs=!std::equal(net.h.begin(),net.h.end(),values);
        assert(!differs || feedback);
        before_delta+=differs;
        if (!differs) return;
        net.scores(net.h.data(),z.env.gain,fact);
        net.scores(values,z.env.gain,score);
        if (std::equal(fact,fact+kActions,score)) return;
        ++score_delta;
        const int alt=controller_action(sites,j,memory::mask,key,0,score);
        if (alt==action) return;
        ++action_delta;
        late_actions+=tick>=50400;
        gather_rest+=(alt==0 && action==5) || (alt==5 && action==0);
        if (first) return;
        first=long(tick+1);
        assert(!(memory::mask & kRandomTies));
        std::ostringstream s;
        s<<uid<<','<<j<<','<<first<<','<<h.age<<','<<action<<','<<alt<<','<<z.env.gain;
        auto list=[&](const int* v,int n) {
            s<<',';
            for (int i=0;i<n;++i) {
                if (i) s<<' ';
                s<<v[i];
            }
        };
        int inputs[7];
        for (int k=0;k<7;++k) inputs[k]=h.back(7-k);
        list(inputs,7); list(h.pre(7),net.size());
        list(net.h.data(),net.size()); list(values,net.size());
        list(score_capture,kActions); list(fact,kActions); list(score,kActions);
        for (const auto& side:z.genes[j].copy) {
            s<<',';
            for (int k=0;k<length(side.size);++k) {
                if (k) s<<' ';
                s<<side.read(k);
            }
        }
        example=s.str();
    }
};

void keep_state(Arena& z,const std::string& path) {
    snapshot(z,path);
    auto* out=std::fopen((path+".prior").c_str(),"wbx");
    assert(out);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& h=z.record[j];
        put(out,z.w.ids()+j);
        put(out,&h.age);
        for (int i=1;i<=std::min(7,h.age);++i) {
            int v=h.back(i);
            put(out,&v);
            put(out,h.pre(i),z.net[j].size());
        }
    }
    if (std::fclose(out)) std::abort();
}
void branch(const Arena& source,const Loop& parent,const Habitat& env,int b,
            const std::string& path) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Loop>(parent);
    w->pool=false;
    w->frozen=true;
    w->q={};
    Test test;
    if (b==1) { test.replace=3; test.from=2; }
    if (b==2) { test.replace=7; test.from=6; }
    diagonal::regime=b==3 ? 1 : b==4 ? 2 : 0;
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,14400,384,false,test,*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
        !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered}) std::cout<<','<<x;
    keep_state(*z,path+"."+std::to_string(b));
    diagonal::regime=0;
}
}
int main(int argc,char** argv) {
    unsigned seed;
    int enabled,control;
    if (argc!=2 || !(std::cin>>seed>>enabled>>control) || enabled<0 || enabled>1 || (control && enabled)) return 2;
    const std::string path=argv[1];
    diagonal::enabled=enabled;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto meter=std::make_unique<Loop>(path);
    auto& w=*meter;
    w.pool=true;
    w.mode=1;
    Test test;
    test.inspect=true;
    long born=0,ticks=0,decisions=0,paid=0,growths=0,points=0,checks=0,probes=0,changes=0;
    ReadingCounts c;
    std::cout<<seed<<','<<enabled;
    for (int i=1;i<=24;++i) {
        w.q={};
        c=play(*z,env,2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        born+=c.births; ticks+=c.ticks; decisions+=c.decisions; paid+=w.q.paid;
        growths+=c.changes.additions;
        points+=c.changes.point_changes;
        checks+=c.checks;
        if (i==1 || i==2) std::cout<<','<<c.active;
        if (i>=22) { probes+=c.probes; changes+=c.different; }
    }
    assert(born==long(z->w.header()[kBirthCount]) && checks==w.checks);
    long cap=0,agents=0,pos=0,neg=0,marks=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& net=z->net[j];
        cap+=net.size()==6;
        long before=pos+neg;
        for (const auto& u:net.units) { pos+=u.self==1; neg+=u.self==-1; }
        agents+=pos+neg!=before;
        for (const auto& m:w.family[j].side) marks+=m.count();
    }
    for (long x:{ticks,decisions,born,paid,growths,points,w.eligible,w.diagonals,w.twin_checks,
                 c.active,c.power,c.deep,cap,agents,pos,neg,w.checks,w.observations,w.older,w.no_loop_probes,
                 w.before_delta,w.score_delta,w.action_delta,w.late,w.late_actions,w.first,
                 w.gather_rest,probes,changes}) std::cout<<','<<x;
    keep_state(*z,path+".entry");
    for (int b=0;b<=1;++b) branch(*z,w,env,b,path);
    if (control) {
        trial(*z,w,env,2,path,marks);
        std::cout<<",,,,,,,,,,,,";
    } else for (int b=2;b<=4;++b) branch(*z,w,env,b,path);
    std::cout<<'\n';
    if (w.first) std::cout<<w.example<<'\n';
    return std::cout.flush() ? 0 : 1;
}
