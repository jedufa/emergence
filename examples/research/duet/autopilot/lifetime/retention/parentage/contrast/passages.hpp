// Methods of the disposable Pedigree observer. Only the original world advances.
struct Passage {
    int energy{}, base[7]{}, totals[7]{};
    growth::Values state;
};
std::vector<Passage> passages[2];

void account_pair(Result& result, int j, std::uint64_t uid, int births) {
    report(result,j,uid,births);
    auto& w=result.world;
    for (int k=0;k<kCapacity;++k) {
        const auto& e=w.events[kCapacity+k];
        if (e.event_kind!=2 || (e.parent_a_id!=uid && e.parent_b_id!=uid)) continue;
        auto partner=e.parent_a_id==uid ? e.parent_b_id : e.parent_a_id;
        for (int i=0;i<kCapacity;++i) if (w.alive(i) && w.ids()[i]==partner) {
            const int balance=field<std::int16_t>(w.row,kEnergyOffset)[i];
            assert(i!=j && result.actions[i]==0 && result.ready[i]>=60);
            assert(balance==result.ready[i]-15);
            logbook<<' '<<e.agent_id<<' '<<e.parent_a_id<<' '<<e.parent_b_id
                   <<' '<<result.ready[i]<<' '<<balance;
            return;
        }
        std::abort();
    }
    logbook<<" 0 0 0 0 0";
}

void families(Result& result) {
    auto& w=result.world;
    for (int k=0;k<kCapacity;++k) {
        const auto& e=w.events[kCapacity+k];
        if (e.event_kind==2)
            logbook<<' '<<e.agent_id<<' '<<e.parent_a_id<<' '<<e.parent_b_id;
    }
}

void passage_probes(Arena& z, int j, int* score, std::uint8_t* poison, int minimum,
                    const std::vector<Passage>& trace) {
    const auto& net=z.net[j];
    const auto uid=z.w.ids()[j];
    const auto tick=z.w.header()[kNextAbsoluteTick]+1;
    const int count=int(trace.size());
    for (int start=2;start<count;++start) {
        const int old=trace[start-1].energy, substitute=trace[start-2].energy;
        if (old==substitute) continue;
        auto state=trace[start-1].state;
        for (int i=start;i<count;++i) {
            const auto& step=trace[i];
            int next[128], alt[7];
            net.apply(state.data(),next,i==start ? substitute : trace[i-1].energy,limit);
            std::copy_n(next,net.size(),state.data());
            if (state==step.state) {
                logbook<<"X "<<uid<<' '<<tick<<' '<<start<<" M "<<i+1<<'\n';
                break;
            }
            net.scores(state.data(),z.env.gain,alt);
            for (int k=0;k<7;++k) alt[k]+=step.base[k];
            const bool change=top(alt)!=top(step.totals);
            if (!change && i+1<count) continue;
            if (!change || i+1<count) {
                logbook<<"X "<<uid<<' '<<tick<<' '<<start<<(change ? " A " : " C ")<<i+1<<'\n';
                break;
            }
            // The very first different choice occurs at this target.
            auto copy=std::make_unique<Result>(z.w);
            int adjusted[kCapacity*kActions];
            std::copy_n(score,kCapacity*kActions,adjusted);
            for (int k=0;k<7;++k) adjusted[7*j+k]+=alt[k]-step.totals[k];
            tick_copy(z,*copy,adjusted,poison,minimum);
            for (int k=0;k<kCapacity;++k) if (z.w.alive(k)) {
                assert((sham->actions[k]!=copy->actions[k])==(j==k));
                const auto* expected=k==j ? alt : sham->points[k];
                assert(std::equal(expected,expected+7,copy->points[k]));
            }
            logbook<<"P "<<uid<<' '<<tick<<' '<<start<<' '<<old<<' '<<substitute;
            for (int h:state) logbook<<' '<<h;
            for (int s:alt) logbook<<' '<<s;
            account_pair(*copy,j,uid,z.w.header()[kBirthCount]);
            families(*sham);
            families(*copy);
            logbook<<'\n';
        }
    }
}

void contrast(Arena& z, int* score, std::uint8_t* poison, int minimum) {
    const auto tick=z.w.header()[kNextAbsoluteTick]+1;
    constexpr std::uint64_t actors[2]={/* actors */};
    constexpr std::uint64_t begins[2]={/* begins */}, ends[2]={/* ends */};
    constexpr std::uint64_t targets[3]={/* targets */}, owners[3]={/* owners */};
    if (!frozen || tick<=std::min(begins[0],begins[1]) || tick>std::max(ends[0],ends[1])) return;
    assert(!collect_scores && !sham && !(memory::mask&kRandomTies) && minimum==60);
    assert(z.env.gain==96 && gate::duration==2400);
    collect_scores=true;
    sham=std::make_unique<Result>(z.w);
    tick_copy(z,*sham,score,poison,minimum);
    ++steps;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto uid=z.w.ids()[j];
        if (uid!=actors[0] && uid!=actors[1]) continue;
        const int index=uid==actors[1];
        if (tick>ends[index]) continue;
        auto& trace=passages[index];
        auto& w=sham->world;
        const auto& net=z.net[j];
        const int age=z.record[j].age;
        assert(occupants[j].id==uid && int(trace.size())==age);
        assert(w.alive(j) && w.ids()[j]==uid && net.size()<=128);
        const int energy=field<std::int16_t>(w.row,kEnergyOffset)[j];
        if (age) assert(z.record[j].back(1)==trace.back().energy);
        Passage p;
        p.state=net.h;
        p.energy=energy;
        int priv[7];
        net.scores(net.h.data(),z.env.gain,priv);
        for (int a=0;a<7;++a) {
            p.totals[a]=sham->points[j][a];
            p.base[a]=p.totals[a]-priv[a];
        }
        logbook<<"D "<<uid<<' '<<tick<<' '<<age+1<<' '<<net.size();
        for (int h:p.state) logbook<<' '<<h;
        for (int s:p.base) logbook<<' '<<s;
        for (int s:p.totals) logbook<<' '<<s;
        account_pair(*sham,j,uid,z.w.header()[kBirthCount]);
        logbook<<'\n';
        trace.push_back(p);
        for (int i=0;i<3;++i) if (tick==targets[i] && uid==owners[i])
            passage_probes(z,j,score,poison,minimum,trace);
    }
    std::fill_n(captures,kCapacity,0);
}
