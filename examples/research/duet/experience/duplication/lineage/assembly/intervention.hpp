// Used only in the private instrumented research driver.
struct BirthEdit {
    const char* name;
    int agent,tick,side,site,expected;
    bool also_copy=false,sham=false;
};
constexpr BirthEdit tests[]={
    {"restart",0,0,0,0,0},
    {"old_sensor",108217,36938,0,0,1},
    {"source",114612,39025,1,19,-1},
    {"copy",114612,39025,1,31,-1},
    {"source_and_copy",114612,39025,1,19,-1,true},
    {"first_hidden_sensor",122725,41748,1,0,-1},
    {"first_choice_rest",127625,43390,0,24,-1},
    {"late_row2_sensor",131839,44834,0,22,-1},
    {"late_row1_sensor",132141,44933,0,10,-1},
    {"late_incoming",135620,46107,1,33,-1},
    {"first_marked_sensor",137468,46712,1,0,-1},
    {"late_rest",140665,47788,1,24,-1},
    {"dominant_sensor",144429,49078,0,0,-1},
    {"sham",144429,49078,0,0,-1,false,true},
};
struct ActionTape {
    std::array<std::uint64_t,kCapacity> ids{};
    std::array<std::uint8_t,kCapacity> actions{};
};
struct Intervene : Spare {
    const BirthEdit& target;
    std::vector<ActionTape>& tape;
    std::array<std::uint64_t,kCapacity> ids{};
    int hit=0,first=0,slot=-1,real=-1,alt=-1,differences=0;
    std::uint64_t first_agent=0;
    bool carries[kCapacity][2]{};
    Intervene(const Spare& w,const BirthEdit& t,std::vector<ActionTape>& log)
        :Spare(w),target(t),tape(log){}
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& g=z.genes[j];
        const auto tick=z.w.header()[kNextAbsoluteTick];
        Spare::birth(z,j,e,key);
        if (e.agent_id==unsigned(target.agent)) {
            ++hit;
            assert(hit==1 && tick==unsigned(target.tick));
            const int a=target.side;
            const auto pid=a ? e.parent_b_id : e.parent_a_id;
            const auto which=(bits>>a)&1u;
            const auto& donor=z.genes[z.by_id.at(pid)].copy[which];
            assert(!donor.read(target.site));
            assert(g.copy[a].read(target.site)==target.expected);
            auto clear=[&](int site) {
                auto& s=g.copy[a];
                assert(s.read(site) && !donor.read(site));
                if (site==31) {
                    assert(family[j].side[a][site]);
                    family[j].side[a].reset(site);
                } else assert(!family[j].side[a][site]);
                s.bases[site]=0;
            };
            clear(target.site);
            if (target.also_copy) clear(31);
            if (target.agent==114612) family[j].twin=-1;
            else assert(family[j].twin==-1);
            z.net[j].express(g,false);
            if (target.sham) {
                assert(target.agent==144429);
                g.copy[a].bases[target.site]=Allele(target.expected);
                z.net[j].express(g,false);
            }
        }
        for (int a:{0,1}) {
            const auto p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int which=(bits>>a)&1u;
            carries[j][a]=carries[p][which] && g.copy[a].read(31)==-1;
        }
        // Only identify the original link before a branch can diverge.
        if (e.agent_id==114612 && tick==39025 && !first &&
            family[j].side[1][31] && g.copy[1].read(31)==-1) carries[j][1]=true;
    }
    void charge(Arena& z,uint2 key,int* scores) {
        if (!first) for (int j=0;j<kCapacity;++j) ids[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
        Spare::charge(z,key,scores);
    }
    void after(Arena&,std::uint64_t tick) {
        if (first) return;
        assert(tick>=36000 && tick<57600);
        auto& source=tape.at(tick-36000);
        if (!target.agent) {
            source.ids=ids;
            for (int j=0;j<kCapacity;++j) if (ids[j]) source.actions[j]=gate::action[j];
            return;
        }
        assert(ids==source.ids);
        for (int j=0;j<kCapacity;++j) if (ids[j] && source.actions[j]!=gate::action[j]) {
            ++differences;
            if (first) continue;
            assert(hit==1 && tick>=unsigned(target.tick));
            first=int(tick+1);
            slot=j;
            first_agent=ids[j];
            real=source.actions[j];
            alt=gate::action[j];
        }
    }
};

inline bool second_difference(const Pair& g) {
    if (g.size()<3) return false;
    const int a=sgn(g.get(input(0))),b=sgn(g.get(input(1))),c=g.edge(1,0,false);
    const int d=sgn(g.get(input(2))),e=g.edge(2,0,false),f=g.edge(2,1,false);
    return d==-1 && a*e+b*f==2 && a*c*f==-1;
}

void replay_edits(const Arena& source,const Spare& parent,const Habitat& env,const std::string& base) {
    std::vector<ActionTape> log(21600);
    std::ofstream out(base+".interventions.csv");
    out<<"arm,agent,tick,side,site,also_copy,sham,first_decision,slot,first_agent,factual,other,"
          "differences,at_fork,depth3,formula,root_marks,root_formula,marks\n";
    for (const auto& target:tests) {
        auto z=std::make_unique<Arena>(source);
        auto w=std::make_unique<Intervene>(parent,target,log);
        ReadingCounts c;
        Test test;
        test.inspect=true;
        for (int block=15;block<24;++block) {
            w->q={};
            c=play(*z,env,2400,144,true,test,*w);
            assert(c.checks==w->q.audited && w->closed);
        }
        assert(w->hit==int(target.agent!=0));
        long marks=0,root_marks=0,dd=0,root_dd=0;
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            for (const auto& m:w->family[j].side) marks+=m.count();
            const int present=w->carries[j][0]+w->carries[j][1];
            root_marks+=present;
            const bool formula=second_difference(z->genes[j]);
            dd+=formula;
            root_dd+=present && formula;
        }
        const auto path=base+"."+target.name;
        snapshot(*z,path+".entry");
        std::cout<<target.name;
        trial(*z,*w,env,0,path,marks);
        std::cout<<'\n'<<std::flush;
        // A pre-copy divergence invalidates the historical root identity.
        const bool same_origin=!w->first || w->first>39025;
        out<<target.name<<','<<target.agent<<','<<target.tick<<','<<target.side<<','<<target.site
           <<','<<target.also_copy<<','<<target.sham<<','<<w->first<<','<<w->slot<<','<<w->first_agent
           <<','<<w->real<<','<<w->alt<<','<<w->differences<<','<<c.active<<','<<c.deep
           <<','<<dd<<','<<(same_origin ? root_marks : -1)<<','<<(same_origin ? root_dd : -1)
           <<','<<marks<<'\n'<<std::flush;
        assert(out);
    }
}
