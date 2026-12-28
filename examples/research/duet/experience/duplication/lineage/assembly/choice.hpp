// Used after intervention.hpp in a disposable build for a one-decision perturbation.
struct Choice : Intervene {
    std::vector<ActionTape>& rest;
    std::vector<int>& nearby;
    std::vector<std::uint8_t>& native;
    int which,add;
    int before=-1,predicted=-1,energy=-1,age=-1,applications=0,matched_until=0;
    std::uint64_t uid=0;
    bool same_after=true;
    Choice(const Spare& parent,const BirthEdit& target,std::vector<ActionTape>& tape,
           std::vector<ActionTape>& rest,std::vector<int>& nearby,std::vector<std::uint8_t>& native,
           int which,int add)
        :Intervene(parent,target,tape),rest(rest),nearby(nearby),native(native),which(which),add(add){}
    void charge(Arena& z,uint2 key,int* scores) {
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const bool baseline=!target.agent && !add;
        if (tick==43402) {
            assert(z.w.ids()[21]==127625 && z.w.alive(21) && z.w.alive(which));
            if (baseline) native.assign(z.w.row,z.w.row+kStateBytes);
            assert(native.size()==kStateBytes && std::equal(native.begin(),native.end(),z.w.row));
            uid=z.w.ids()[which];
            energy=field<std::int16_t>(z.w.row,kEnergyOffset)[which];
            age=z.record[which].age;
        }
        Intervene::charge(z,key,scores);
        if (tick!=43402) return;
        ++applications;
        alignas(64) std::uint8_t sites[kStateBytes];
        std::memcpy(sites,z.w.row,kStateBytes);
        for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
        auto action=[&](int j,int extra) {
            int v[kActions];
            std::copy_n(scores+j*kActions,kActions,v);
            v[0]+=extra;
            return controller_action(sites,j,memory::mask,key,0,v);
        };
        if (baseline) {
            for (int j=0;j<kCapacity;++j) if (j!=21 && z.w.alive(j)
                    && action(j,0)==5 && action(j,96)==0) nearby.push_back(j);
            auto order=[&](int j) {
                return std::array<int,3>{std::abs(gate::before[j]-energy),
                                         std::abs(z.record[j].age-age),j};
            };
            std::sort(nearby.begin(),nearby.end(),[&](int i,int j){return order(i)<order(j);});
        }
        before=action(which,0);
        predicted=action(which,add);
        assert(before==(target.agent ? 0 : 5));
        assert(predicted==(add ? 5-before : before));
        scores[which*kActions]+=add;
    }
    void after(Arena&,std::uint64_t tick) {
        const bool baseline=!target.agent && !add;
        const bool copy_control=target.agent==114612 && !add;
        auto& control=tape.at(tick-36000);
        auto& removed=rest.at(tick-36000);
        if (baseline || copy_control) {
            auto& out=baseline ? control : removed;
            out.ids=ids;
            for (int j=0;j<kCapacity;++j) if (ids[j]) out.actions[j]=gate::action[j];
        }
        if (tick<=43402) {
            assert(control.ids==ids);
            if (tick==43402) assert(gate::action[which]==predicted);
            int changed=0;
            for (int j=0;j<kCapacity;++j) if (ids[j] && control.actions[j]!=gate::action[j]) {
                assert(tick==43402 && j==which && control.actions[j]==5 && gate::action[j]==0);
                ++changed;
            }
            assert(changed==int(tick==43402 && predicted==0));
            return;
        }
        if (baseline || copy_control || which!=21 || !same_after) return;
        const auto& matched=predicted==0 ? removed : control;
        assert(matched.ids==ids);
        for (int j=0;j<kCapacity;++j) if (ids[j] && matched.actions[j]!=gate::action[j]) {
            same_after=false;
            matched_until=int(tick+1);
            break;
        }
    }
};

void replay_choices(const Arena& source,const Spare& parent,const Habitat& env,const std::string& base) {
    std::vector<ActionTape> log(21600),rest(21600);
    std::vector<int> nearby;
    std::vector<std::uint8_t> native;
    std::ofstream out(base+".choice.csv");
    out<<"arm,background,agent,slot,energy,age,rest_delta,before,after,comparison,next_difference,"
          "nearby_candidates,at_fork,depth3,formula,root_marks,root_formula\n";
    auto attempt=[&](std::string name,int background,int which,int delta) {
        auto z=std::make_unique<Arena>(source);
        auto w=std::make_unique<Choice>(parent,tests[background],log,rest,nearby,native,which,delta);
        ReadingCounts c;
        Test test;
        test.inspect=true;
        for (int block=15;block<24;++block) {
            w->q={};
            c=play(*z,env,2400,144,true,test,*w);
            assert(c.checks==w->q.audited && w->closed);
        }
        assert(w->hit==int(background!=0) && w->applications==1);
        long marks=0,root_marks=0,dd=0,root_dd=0;
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            for (const auto& m:w->family[j].side) marks+=m.count();
            int present=w->carries[j][0]+w->carries[j][1];
            root_marks+=present;
            const bool formula=second_difference(z->genes[j]);
            dd+=formula;
            root_dd+=present && formula;
        }
        const auto path=base+"."+name;
        snapshot(*z,path+".entry");
        std::cout<<name;
        trial(*z,*w,env,0,path,marks);
        std::cout<<'\n'<<std::flush;
        const char* cmp=which!=21 || name=="restart" || name=="copy" ? "" :
                        (w->predicted==0 ? "copy" : "restart");
        out<<name<<','<<tests[background].name<<','<<w->uid<<','<<which<<','<<w->energy<<','<<w->age
           <<','<<delta<<','<<w->before<<','<<w->predicted<<','<<cmp<<','<<w->matched_until
           <<','<<nearby.size()<<','<<c.active<<','<<c.deep<<','<<dd<<','<<root_marks<<','<<root_dd
           <<'\n'<<std::flush;
        assert(out);
    };
    assert(tests[3].agent==114612 && tests[3].site==31 && tests[6].agent==127625 && tests[6].site==24);
    attempt("restart",0,21,0);
    attempt("copy",3,21,0);
    attempt("first_choice_rest",6,21,0);
    attempt("factual_rest_once",0,21,96);
    attempt("copy_gather_once",3,21,-96);
    attempt("motor_gather_once",6,21,-96);
    for (int k=0;k<std::min(4,int(nearby.size()));++k)
        attempt("nearby"+std::to_string(k+1),0,nearby[k],96);
    std::ofstream image(base+".native",std::ios::binary);
    image.write(reinterpret_cast<const char*>(native.data()),native.size());
    image.close();
    assert(image);
}
