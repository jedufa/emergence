// Additional methods inside the disposable Pedigree observer. Each
// shadow differs only in the reading taken at one historical update.
struct Probe {
    int start{},original{},previous{};
    growth::Values state;
};
struct Shadow {
    std::uint64_t id{};
    growth::Values prior;
    std::vector<Probe> open;
};
Shadow shadows[kCapacity];
long stale_eligible{}, merged{}, ended{}, switched{}, physical{}, unqueried{}, comparisons{};

static int vote(const growth::Circuit& net,const int* state,int gain) {
    return net.size()<5 ? 0 : growth::sgn(state[4])*gain*net.units[4].out[0];
}

static bool transfer(const int* before,int delta,int target) {
    int copy[7];
    std::copy_n(before,7,copy);
    copy[0]+=delta;
    return top(copy)==target && margin(copy,target)>0;
}

static std::uint64_t child(Result& result,std::uint64_t uid) {
    auto& w=result.world;
    std::uint64_t id=0;
    for (int j=0;j<kCapacity;++j) {
        const auto& e=w.events[kCapacity+j];
        if (e.event_kind==2 && (e.parent_a_id==uid || e.parent_b_id==uid)) {
            assert(!id && e.agent_id>uid);
            id=e.agent_id;
        }
    }
    return id;
}

void stale(Arena& z,int* score,std::uint8_t* poison,int minimum) {
    if (!frozen) return;
    assert(!collect_scores && !sham && !(memory::mask&kRandomTies) && minimum==60);
    assert(z.env.gain==96 && gate::duration==2400);
    collect_scores=true;
    sham=std::make_unique<Result>(z.w);
    tick_copy(z,*sham,score,poison,minimum);
    ++steps;
    for (int j=0;j<kCapacity;++j) {
        if (!z.w.alive(j) || !occupants[j].id) continue;
        const auto uid=occupants[j].id;
        assert(uid==z.w.ids()[j]);
        auto& history=shadows[j];
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        const int age=h.age;
        const int gain=z.env.gain;
        const auto tick=z.w.header()[kNextAbsoluteTick]+1;
        const int* factual=sham->points[j];
        const int first=top(factual);
        const int lead=margin(factual,first);
        assert(first==sham->actions[j] && net.size()>=0 && net.size()<=128);
        ++decisions;
        if (!age) {
            assert(history.open.empty());
            history.id=uid;
            ++acted;
        } else {
            assert(history.id==uid && history.prior.size()==net.h.size());
            const int x=h.back(1);
            int next[128];
            net.apply(history.prior.data(),next,x,limit);
            assert(std::equal(net.h.begin(),net.h.end(),next) && x>0);
            for (auto& probe:history.open) {
                net.apply(probe.state.data(),next,x,limit);
                std::copy_n(next,net.size(),probe.state.data());
            }
            if (age>=2 && h.back(2)!=x) {
                assert(h.back(2)>0);
                ++stale_eligible;
                net.apply(history.prior.data(),next,h.back(2),limit);
                history.open.push_back({age,x,h.back(2),growth::Values(next,next+net.size())});
            }
        }
        // Recreate the base with the complete factual circuit and use
        // exactly these physical scores for all versions at this tick.
        int own[7];
        net.scores(net.h.data(),gain,own);
        int keep=0;
        std::unique_ptr<Result> variants[7];
        for (auto& p:history.open) {
            if (p.state==net.h) {
                ++merged;
                continue;
            }
            int other[7];
            net.scores(p.state.data(),gain,other);
            for (int a=0;a<7;++a) other[a]+=factual[a]-own[a];
            const int winner=top(other);
            ++comparisons;
            if (winner==first) {
                if (&p!=&history.open[keep]) history.open[keep]=std::move(p);
                ++keep;
                continue;
            }
            ++switched;
            const int gap=margin(other,winner);
            const int actual_vote=vote(net,net.h.data(),gain);
            const int alt_vote=vote(net,p.state.data(),gain);
            const int change=alt_vote-actual_vote;
            const bool fifth=lead && gap && transfer(factual,change,winner)
                                           && transfer(other,-change,first);
            if (!variants[winner]) {
                ++physical;
                auto& r=variants[winner];
                r=std::make_unique<Result>(z.w);
                int adjusted[kCapacity*kActions];
                std::copy_n(score,kCapacity*kActions,adjusted);
                for (int k=0;k<7;++k) adjusted[7*j+k]+=other[k]-factual[k];
                tick_copy(z,*r,adjusted,poison,minimum);
                for (int k=0;k<kCapacity;++k) if (z.w.alive(k)) {
                    assert((sham->actions[k]!=r->actions[k])==(j==k));
                    const int* expected=k==j ? other : sham->points[k];
                    assert(std::equal(expected,expected+7,r->points[k]));
                }
            }
            auto& alt=*variants[winner];
            assert(alt.actions[j]==winner);
            // The physical consequence of an action is independent of
            // its winning margin. Record this probe's own margin below.
            const auto cu=child(*sham,uid);
            const auto cv=child(alt,uid);
            const bool alive=sham->world.alive(j) && sham->world.ids()[j]==uid;
            const bool survives=alt.world.alive(j) && alt.world.ids()[j]==uid;
            assert(!(cu && cv) && (!cu || (alive && first==0)) && (!cv || (survives && winner==0)));
            logbook<<uid<<' '<<tick<<' '<<age+1<<' '<<net.size()<<' '<<p.start
                   <<' '<<p.original<<' '<<p.previous<<' '<<first<<' '<<winner<<' '
                   <<lead<<' '<<gap<<' '<<actual_vote<<' '<<alt_vote<<' '<<fifth
                   <<' '<<alive<<' '<<survives<<' '<<cu<<' '<<cv<<' '
                   <<sham->world.header()[kBirthCount]-z.w.header()[kBirthCount]<<' '
                   <<alt.world.header()[kBirthCount]-z.w.header()[kBirthCount]<<' '
                   <<sham->ready[j]<<' '<<alt.ready[j]<<' '
                   <<sham->intake[j]<<' '<<alt.intake[j]<<'\n';
        }
        history.open.resize(keep);
        if (!sham->world.alive(j) || sham->world.ids()[j]!=uid || tick==72000) {
            ended+=keep;
            history.open.clear();
            if (tick==72000 && sham->world.alive(j) && sham->world.ids()[j]==uid && age>=1) {
                const int final=field<std::int16_t>(sham->world.row,kEnergyOffset)[j];
                if (final!=h.back(1)) ++unqueried;
            }
        }
        history.prior=net.h;
    }
    std::fill_n(captures,kCapacity,0);
}

void stale_finish() {
    assert(!sham && !collect_scores && acted<=born && stale_eligible==merged+switched+ended);
    for (auto& h:shadows) assert(h.open.empty());
    logbook<<"T "<<born<<' '<<acted<<' '<<decisions<<' '<<steps<<' '<<stale_eligible<<' '
           <<unqueried<<' '<<merged<<' '<<ended<<' '<<switched<<' '<<physical<<' '
           <<comparisons<<'\n';
    logbook.close();
    assert(logbook);
}
