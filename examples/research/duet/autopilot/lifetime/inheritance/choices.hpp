// Inside Pedigree in the temporary CPU observer. Every substitution
// runs after the final historical tick. No counterfactual enters the world.
struct Choice {
    int action{},energy{};
    std::array<int,7> base{};
};
struct Record {
    std::vector<Choice> past;
};
std::map<std::uint64_t,Record> selected;
std::vector<growth::Circuit> initial;
std::array<std::uint64_t,kCapacity> pending{};
int contributions[kCapacity][7]{};

void prepare(const std::string& base) {
    std::ifstream in(base+".wanted");
    std::uint64_t uid;
    while (in>>uid) selected.emplace(uid,Record{});
    assert(in.eof() && selected.size()==487);
}

void before_choice(Arena& z) {
    const auto now=field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick];
    if (now<72000-512) return;
    assert(!collect_scores && frozen && !(memory::mask&kRandomTies));
    collect_scores=true;
    for (int j=0;j<kCapacity;++j) {
        pending[j]=0;
        captures[j]=0;
        if (!z.w.alive(j)) continue;
        const auto uid=field<std::uint64_t>(z.w.row,kAgentIdOffset)[j];
        auto it=selected.find(uid);
        if (it==selected.end()) continue;
        auto& history=it->second.past;
        assert(z.record[j].age==int(history.size()));
        pending[j]=uid;
        z.net[j].scores(z.net[j].h.data(),z.env.gain,contributions[j]);
    }
}

void after_choice(Arena& z) {
    if (!collect_scores) return;
    collect_scores=false;
    for (int j=0;j<kCapacity;++j) if (pending[j]) {
        assert(z.w.alive(j) && z.w.ids()[j]==pending[j] && captures[j]==7);
        Choice step;
        step.action=gate::action[j];
        step.energy=z.record[j].back(1);
        assert(step.energy==field<std::int16_t>(z.w.row,kEnergyOffset)[j]);
        assert(step.action==std::max_element(totals[j],totals[j]+7)-totals[j]);
        for (int a=0;a<7;++a) step.base[a]=totals[j][a]-contributions[j][a];
        selected.at(pending[j]).past.push_back(step);
    }
}

int first_difference(const Record& member,growth::Circuit net,int gain) const {
    // Includes choice one from zero state. Read the resulting energy
    // only after a matching decision.
    std::fill(net.h.begin(),net.h.end(),0);
    int index=0;
    for (const auto& step:member.past) {
        int scores[7];
        net.scores(net.h.data(),gain,scores);
        for (int k=0;k<7;++k) scores[k]+=step.base[k];
        ++index;
        if (step.action!=std::max_element(scores,scores+7)-scores) return index;
        net.step(step.energy,limit);
    }
    return 0;
}

void finish(Arena& z,const std::string& base) {
    assert(z.live()==int(selected.size()) && initial.size()==512 && !collect_scores);
    std::ofstream out(base+".choices"), matches(base+".matches");
    for (const auto& [uid,member]:selected) {
        const int j=z.by_id.at(uid);
        const auto& h=member.past;
        assert(z.w.alive(j) && z.w.ids()[j]==uid && z.record[j].age==int(h.size()));
        assert(!first_difference(member,z.net[j],z.env.gain));
        out<<uid<<' '<<h.size();
        for (const auto& step:h) {
            out<<' '<<step.action<<' '<<step.energy;
            for (int v:step.base) out<<' '<<v;
        }
        out<<'\n';
        matches<<uid<<' '<<first_difference(member,growth::Circuit{},z.env.gain);
        for (const auto& net:initial) matches<<' '<<first_difference(member,net,z.env.gain);
        matches<<'\n';
    }
    out.close(); matches.close();
    assert(out && matches);
}
