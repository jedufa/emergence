#include "../world.cpp"

namespace {
// The previous blank rank alleles are now the additional sensory channel.
struct Sense : Spare {
    using Spare::Spare;
    long count{},copied{},checks{},last{},suppressed{},replaced{},old_energy{},mismatch{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        if (!extra::law || frozen) return;
        const int src=family[j].twin;
        if (src<0) return;
        auto& g=z.genes[j];
        const int n=g.size()-1;
        const int a=g.copy[0].size==n+1 ? 0 : 1;
        assert(g.copy[1-a].size<=n && g.get(rank(n))==0);
        const int second=sgn(g.get(rank(src)));
        g.copy[a].bases[rank(n)]=Allele(second);
        ++count;
        copied+=second!=0;
        z.net[j].express(g,false);
        assert(z.net[j].units[n].extra_sense==z.net[j].units[src].extra_sense);
    }
    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        Spare::value(z,j,sites,key,action,bad);
        if (!extra::law) return;
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        int values[128],score[kActions];
        h.replay(net,limit,values,128);
        assert(std::equal(net.h.begin(),net.h.end(),values));
        ++checks;
        if (field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick]<50400) return;
        ++last;
        auto alt=[&](int cut,int change,int replacement) {
            h.replay(net,limit,values,128,change,replacement,false,cut);
            net.scores(values,z.env.gain,score);
            return controller_action(sites,j,memory::mask,key,0,score);
        };
        suppressed+=action!=alt(1,0,0);
        replaced+=action!=alt(2,0,0);
        old_energy+=h.age>=3 && action!=alt(0,3,h.back(2));
    }
};

void save_state(Arena& z,const std::string& path) {
    snapshot(z,path);
    auto* out=std::fopen((path+".inputs").c_str(),"wbx");
    assert(out);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& h=z.record[j];
        put(out,z.w.ids()+j);
        put(out,&h.age);
        for (int i=1;i<=std::min(6,h.age);++i) {
            const int v=h.aux_back(i);
            put(out,&v);
        }
    }
    if (std::fclose(out)) std::abort();
}
void branch(const Arena& source,const Sense& parent,const Habitat& env,int b,
            const std::string& path) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Sense>(parent);
    w->pool=false;
    w->frozen=true;
    w->q={};
    Test test;
    if (b==1) { test.replace=3; test.from=2; }
    extra::cut=b==2 ? 1 : b==3 ? 2 : 0;
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,14400,384,false,test,*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
        !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered}) std::cout<<','<<x;
    save_state(*z,path+"."+std::to_string(b));
    extra::cut=0;
}
}
int main(int argc,char** argv) {
    unsigned seed;
    int law,control;
    if (argc!=2 || !(std::cin>>seed>>law>>control) || law<0 || law>4 || (control && law)) return 2;
    const std::string path=argv[1];
    extra::law=law;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto meter=std::make_unique<Sense>(path);
    auto& w=*meter;
    w.pool=true;
    w.mode=1;
    Test test;
    test.inspect=true;
    long born=0,ticks=0,decisions=0,paid=0,growths=0,points=0,checks=0;
    ReadingCounts c;
    std::cout<<seed<<','<<law;
    for (int i=1;i<=24;++i) {
        w.q={};
        c=play(*z,env,2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        born+=c.births; ticks+=c.ticks; decisions+=c.decisions; paid+=w.q.paid;
        growths+=c.changes.additions;
        points+=c.changes.point_changes;
        checks+=c.checks;
        if (i==1 || i==2) std::cout<<','<<c.active;
    }
    assert(born==long(z->w.header()[kBirthCount]));
    assert(!law || (w.count==w.eligible && w.checks==checks));
    long cap=0,sensed=0,sensor_rows=0,marks=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& net=z->net[j];
        cap+=net.size()==6;
        long before=sensor_rows;
        for (const auto& u:net.units) sensor_rows+=u.extra_sense!=0;
        sensed+=sensor_rows!=before;
        for (const auto& m:w.family[j].side) marks+=m.count();
    }
    for (long x:{ticks,decisions,born,paid,growths,points,w.eligible,w.copied,w.twin_checks,
                 c.active,c.power,c.deep,cap,sensed,sensor_rows,w.checks,w.last,w.suppressed,
                 w.replaced,w.old_energy,extra::nonempty,extra::changed,extra::singletons,
                 extra::eligible_ticks}) std::cout<<','<<x;
    save_state(*z,path+".entry");
    for (int b=0;b<=1;++b) branch(*z,w,env,b,path);
    if (control) {
        trial(*z,w,env,2,path,marks);
        std::cout<<",,,,,,";
    } else {
        for (int b=2;b<=3;++b) branch(*z,w,env,b,path);
    }
    std::cout<<'\n';
    return std::cout.flush() ? 0 : 1;
}
