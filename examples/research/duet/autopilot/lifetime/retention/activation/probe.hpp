// Extra observation inside the temporary Pedigree build. The native
// controller, world, mating and payment functions receive no new inputs.
struct Snapshot {
    std::uint64_t uid{};
    int age{}, private_scores[kActions]{};
    std::vector<int> hidden;
};
std::map<std::uint64_t,int> watch;
Snapshot prior[kCapacity];
std::ofstream observations;

void start_observing(const std::string& base) {
    std::ifstream in(base+".observe");
    std::uint64_t uid;
    while (in>>uid) assert(watch.emplace(uid,0).second);
    assert(in.eof() && !watch.empty());
    observations.open(base+".active");
    assert(observations);
}

void note_state(Arena& z) {
    if (!collect_scores) return;
    assert(z.env.gain==96 && gate::duration==2400);
    for (int j=0;j<kCapacity;++j) {
        auto& snap=prior[j];
        snap.uid=0;
        if (!z.w.alive(j)) continue;
        const auto id=field<std::uint64_t>(z.w.row,kAgentIdOffset)[j];
        auto it=watch.find(id);
        if (it==watch.end()) continue;
        snap.uid=id;
        snap.age=z.record[j].age;
        assert(snap.age==it->second);
        const auto& net=z.net[j];
        snap.hidden.assign(net.h.begin(),net.h.begin()+net.size());
        net.scores(net.h.data(),z.env.gain,snap.private_scores);
    }
}

void note_choice(Arena& z,std::uint64_t tick) {
    if (!collect_scores) return;
    assert(tick+1==z.w.header()[kNextAbsoluteTick]);
    for (int j=0;j<kCapacity;++j) {
        const auto& snap=prior[j];
        if (!snap.uid) continue;
        const int action=gate::action[j];
        assert(captures[j]==7 && action==std::max_element(totals[j],totals[j]+7)-totals[j]);
        const bool same=z.w.alive(j) && z.w.ids()[j]==snap.uid;
        const auto& death=z.w.events[j];
        int energy=0;
        if (same) {
            assert(death.event_kind!=1 && z.record[j].age==snap.age+1);
            energy=z.record[j].back(1);
            assert(energy>0 && energy==field<std::int16_t>(z.w.row,kEnergyOffset)[j]);
        } else {
            // Fatal actions have no subsequent private update. A newborn
            // may already occupy the old slot.
            assert(death.event_kind==1 && death.agent_id==snap.uid && death.absolute_tick==tick);
        }
        observations<<snap.uid<<' '<<tick+1<<' '<<snap.age+1<<' '<<action<<' '<<energy;
        for (int v:snap.hidden) observations<<' '<<v;
        for (int k=0;k<7;++k) observations<<' '<<totals[j][k]-snap.private_scores[k];
        for (int v:totals[j]) observations<<' '<<v;
        if (same) for (int k=0;k<z.net[j].size();++k) observations<<' '<<z.net[j].h[k];
        observations<<'\n';
        ++watch.at(snap.uid);
    }
}

void stop_observing() {
    observations.close();
    assert(observations);
}
