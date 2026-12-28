// Challenge-only observer. Neither the circuits nor the real score tape
// receive any private intervention. Included after Spare in the CPU study.
namespace observed {
constexpr int fork_tick=57600, horizon=14400;
static_assert(kActions==7);
using Vote=std::array<int,7>;
using Terms=std::array<int,3>;
enum Class { change, second, other, absent };
constexpr const char* names[]={"change","second","other","absent"};
constexpr int stops[]={64,256,512,1024,horizon};

template<class T>
void vector_text(std::ostream& out,const T& a) {
    for (int i=0;i<int(a.size());++i) out<<(i ? " " : "")<<a[i];
}
int sat(int v) { return std::clamp(v,-limit,limit); }

struct Row {
    int born{},x{},y{},u{},v{},w{},t{};
    Class group{};
    bool marked_target{};
    Vote motor{};
    explicit Row()=default;
    Row(const Pair& g,const Descent& marks,int step):born(step) {
        if (g.size()<3) { group=absent; return; }
        x=sgn(g.get(0)); y=sgn(g.get(10)); v=sgn(g.get(19));
        t=sgn(g.get(22)); u=sgn(g.get(31)); w=sgn(g.get(33));
        const Terms poly{t,u*x+w*y,w*v*x};
        group=poly==Terms{0,1,-1} ? change : poly==Terms{-1,2,-1} ? second : other;
        for (int k=0;k<7;++k) motor[k]=g.get(24+k);
        // Cross-check the narrower, marked-carrier sample from function/.
        int unmarked=0;
        for (int a:{0,1}) if (!marks.side[a][31]) unmarked+=g.copy[a].read(31);
        marked_target=group==second && sgn(unmarked)*x+w*y==1;
    }
    int hidden(int a,int b,int c) const {
        return sat(t*a+u*sat(x*b)+w*sat(y*b+v*sat(x*c)));
    }
};

struct Effect {
    int age{},a{},b{},c{},hidden{},raw{},actual{},removed{},repeat{};
    int potential{},earlier{},fee{},positive=-1,negative=-1;
    bool same{},bad{},score_changed{};
    Vote base{};
};
struct Count {
    long decisions{},clipped{},nonzero{},new_scores{},different{},gather{},rest{},other_switch{};
    long wins{},losses{},credit{},regret{},same{},paired{},yes{},no{},both{},neither{},changed_c{};
    long good_gather{},bad_gather{},good_rest{},bad_rest{};
    void add(const Effect& e) {
        ++decisions;
        clipped+=e.raw!=e.hidden;
        nonzero+=e.hidden!=0;
        new_scores+=e.score_changed;
        changed_c+=e.actual!=e.repeat;
        same+=e.same;
        if (e.positive>=0) {
            ++paired;
            if (e.positive==5 && e.negative!=5) ++yes;
            else if (e.positive!=5 && e.negative==5) ++no;
            else if (e.positive==5) ++both;
            else ++neither;
        }
        if (e.actual==e.removed) return;
        ++different;
        if (e.actual==5 && e.removed==0) {
            ++gather;
            (e.bad ? bad_gather : good_gather)++;
        } else if (e.actual==0 && e.removed==5) {
            ++rest;
            (e.bad ? bad_rest : good_rest)++;
        } else { ++other_switch; return; }
        const int net=(e.actual==5 ? 1 : -1)*(e.potential-1);
        wins+=net>0;
        losses+=net<0;
        credit+=std::max(0,net);
        regret+=std::max(0,-net);
    }
    static void header(std::ostream& out) {
        out<<",decisions,clipped,nonzero,new_scores,different,factual_gather,factual_rest,other,"
             "wins,losses,credit,regret,same_site,simple,positive_alone,negative_alone,both,neither,"
             "repeat_changed,good_gather,bad_gather,good_rest,bad_rest\n";
    }
    void emit(std::ostream& out) const {
        for (long z:{decisions,clipped,nonzero,new_scores,different,gather,rest,other_switch,wins,
                     losses,credit,regret,same,paired,yes,no,both,neither,changed_c,
                     good_gather,bad_gather,good_rest,bad_rest}) out<<','<<z;
        out<<'\n';
    }
};

struct Observer : Spare {
    const Habitat& env;
    Row row[kCapacity];
    std::uint64_t before[kCapacity]{};
    int choice[kCapacity]{},harvest[kCapacity]{};
    Count windows[5][2][2][4]{},control;
    std::ofstream entrants,exits,focal,matched;
    Observer(const Spare& parent,Arena& z,const Habitat& field,const std::string& path)
        :Spare(parent),env(field),entrants(path+".entrants"),exits(path+".exits"),
         focal(path+".focal"),matched(path+".matched") {
        frozen=true;
        pool=false;
        q={};
        assert(z.env.gain==96 && !(memory::mask & kRandomTies) && env.delay==2);
        entrants<<"agent,slot,step,age,parent_a,parent_b,strand_a,strand_b,group,motor\n";
        exits<<"agent,last,dead\n";
        focal<<"agent,step,age,A,B,C,hidden,base,actual,removed,repeat,potential,bad,same_site,"
               "earlier,fee,positive,negative\n";
        matched<<"step,newborn_cohort,motor,group";
        Count::header(matched);
        assert(z.live()==512 && z.w.header()[kNextAbsoluteTick]==fork_tick);
        for (int j=0;j<kCapacity;++j) enter(z,j,0,0,0,-1,-1);
    }
    void enter(Arena& z,int j,int step,std::uint64_t a,std::uint64_t b,int x,int y) {
        auto& r=row[j];
        r=Row(z.genes[j],family[j],step);
        assert(r.group!=change || r.motor[5]>r.motor[0]);
        assert(r.group==absent || z.net[j].units[2].out==r.motor);
        entrants<<z.w.ids()[j]<<','<<j<<','<<step<<','<<z.record[j].age<<','
                <<a<<','<<b<<','<<x<<','<<y<<','<<names[r.group]<<',';
        vector_text(entrants,r.motor);
        entrants<<'\n';
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const int step=int(z.w.header()[kNextAbsoluteTick])-fork_tick;
        assert(step>0 && z.record[j].age==0 && z.w.ids()[j]==e.agent_id);
        enter(z,j,step,e.parent_a_id,e.parent_b_id,bits&1u,(bits>>1)&1u);
    }
    Effect inspect(Arena& z,int j,const std::uint8_t* sites,uint2 key,const int* scores) {
        const auto& r=row[j];
        const auto& h=z.record[j];
        const int site=z.w.positions()[j];
        const int resource=field<std::uint16_t>(sites,kResourceOffset)[site];
        const auto* traits=field<std::int16_t>(sites,kExpressedTraitOffset);
        const int amount=std::min(resource,4+(std::abs(int(traits[expressed_trait_index(2,j)]))&3));
        Effect e;
        e.age=h.age;
        e.bad=env.spoiled(site,z.w.header()[kNextAbsoluteTick],384);
        e.potential=e.bad ? -amount : amount;
        e.a=e.age>=1 ? h.back(1) : 0;
        e.b=e.age>=2 ? h.back(2) : 0;
        e.c=e.age>=3 ? h.back(3) : 0;
        e.hidden=r.hidden(e.a,e.b,e.c);
        e.raw=r.t*e.a+(r.u*r.x+r.w*r.y)*e.b+(r.w*r.v*r.x)*e.c;
        assert(r.group==absent ? !e.hidden : z.net[j].h[2]==e.hidden);
        e.actual=controller_action(sites,j,memory::mask,key,0,scores);
        Vote silent{};
        for (int k=0;k<7;++k) {
            silent[k]=scores[k]-sgn(e.hidden)*96*r.motor[k];
            e.score_changed|=silent[k]!=scores[k];
            e.base[k]=silent[k]+pre_adjustment[k];
        }
        auto winner=[&](int value) {
            Vote totals=e.base;
            for (int k=0;k<7;++k) totals[k]+=sgn(value)*96*r.motor[k];
            return int(std::max_element(totals.begin(),totals.end())-totals.begin());
        };
        e.removed=controller_action(sites,j,memory::mask,key,0,silent.data());
        assert(e.actual==winner(e.hidden) && e.removed==winner(0));
        e.repeat=e.age<3 ? e.actual : winner(r.hidden(e.a,e.b,e.b));
        if (e.age>=3) {
            int i=(e.age-2)%2;
            e.same=h.sites[i]==site;
            e.earlier=h.amounts[i];
            e.fee=h.fees[i];
            const int d=std::abs(e.earlier), cost=e.fee+1;
            if (e.same && d>cost && e.c+e.earlier-cost==e.b &&
                e.b+cost-d>=1 && e.b+cost+d<=limit) {
                e.positive=winner(r.hidden(e.a,e.b,e.b+cost-d));
                e.negative=winner(r.hidden(e.a,e.b,e.b+cost+d));
                assert((e.earlier>0 ? e.positive : e.negative)==e.actual);
            }
        }
        return e;
    }
    void charge(Arena& z,uint2 key,int* scores) {
        using Group=std::pair<int,Vote>;
        std::map<Group,std::array<Count,4>> strata;
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const int step=int(tick)-fork_tick+1;
        assert(step>=1 && step<=horizon);
        const int bin=int(std::lower_bound(stops,stops+5,step)-stops);
        alignas(64) std::uint8_t sites[kStateBytes];
        std::memcpy(sites,z.w.row,kStateBytes);
        for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && row[j].group==change && z.record[j].age>=3)
            strata.try_emplace(Group{row[j].born>0,row[j].motor});
        for (int j=0;j<kCapacity;++j) {
            before[j]=0;
            if (!z.w.alive(j)) continue;
            const auto& r=row[j];
            const auto e=inspect(z,j,sites,key,scores+7*j);
            before[j]=z.w.ids()[j];
            choice[j]=e.actual;
            harvest[j]=e.actual==5 ? e.potential : 0;
            windows[bin][r.born>0][e.age>=3][r.group].add(e);
            if (e.age>=3 && !strata.empty()) {
                auto p=strata.find({r.born>0,r.motor});
                if (p!=strata.end()) p->second[r.group].add(e);
            }
            if (r.marked_target && e.age>=3 && (step-1)%19==0) control.add(e);
            if (r.group==change) {
                focal<<before[j]<<','<<step<<','<<e.age<<','<<e.a<<','<<e.b<<','<<e.c<<','
                     <<e.hidden<<',';
                vector_text(focal,e.base);
                for (int x:{e.actual,e.removed,e.repeat,e.potential,int(e.bad),int(e.same),e.earlier,e.fee,
                            e.positive,e.negative}) focal<<','<<x;
                focal<<'\n';
            }
        }
        for (const auto& [g,b]:strata) for (int k=0;k<4;++k) if (b[k].decisions) {
            matched<<step<<','<<g.first<<',';
            vector_text(matched,g.second);
            matched<<','<<names[k];
            b[k].emit(matched);
        }
        Watch::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        const int step=int(tick)-fork_tick+1;
        for (int j=0;j<kCapacity;++j) if (before[j]) {
            assert(gate::action[j]==choice[j] && gate::amount[j]==harvest[j]);
            if (!z.w.alive(j) || z.w.ids()[j]!=before[j])
                exits<<before[j]<<','<<step<<",1\n";
        }
        if (step==horizon) for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
            exits<<z.w.ids()[j]<<','<<step<<",0\n";
    }
    void save(const std::string& path) {
        for (auto* f:{&entrants,&exits,&focal,&matched}) {
            f->close();
            assert(*f);
        }
        std::ofstream out(path+".windows");
        out<<"through,newborn_cohort,mature,group";
        Count::header(out);
        for (int t=0;t<5;++t) for (int b:{0,1}) for (int m:{0,1}) for (int k=0;k<4;++k) {
            out<<stops[t]<<','<<b<<','<<m<<','<<names[k];
            windows[t][b][m][k].emit(out);
        }
        out<<"0,0,1,control";
        control.emit(out);
        out.close();
        assert(out);
    }
};
}
