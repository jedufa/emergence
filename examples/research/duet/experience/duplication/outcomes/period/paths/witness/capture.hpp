std::string evidence;
void record_choice(const Arena& z,int j,int action,int other,int* values,int* score) {
    const auto& net=z.net[j];
    const auto& h=z.record[j];
    if (!evidence.empty() || h.age<6 || !((action==5 && other==0) || (action==0 && other==5))) return;
    assert(!(memory::mask & kRandomTies));
    int fact[7];
    net.scores(net.h.data(),z.env.gain,fact);
    std::ostringstream s;
    s<<field<std::uint64_t>(z.w.row,kAgentIdOffset)[j]<<','<<j<<','
     <<field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick]+1<<','
     <<h.age<<','<<action<<','<<other<<','<<z.env.gain;
    auto list=[&](const int* v,int n) {
        s<<',';
        for (int i=0;i<n;++i) {
            if (i) s<<' ';
            s<<v[i];
        }
    };
    int energy[6],harvest[6];
    for (int i=0;i<6;++i) {
        energy[i]=h.back(6-i);
        harvest[i]=h.aux_back(6-i);
    }
    list(energy,6); list(harvest,6);
    list(net.h.data(),net.size()); list(values,net.size());
    list(score_capture,kActions); list(fact,kActions); list(score,kActions);
    for (const auto& strand:z.genes[j].copy) {
        s<<',';
        for (int i=0;i<length(strand.size);++i) {
            if (i) s<<' ';
            s<<strand.read(i);
        }
    }
    evidence=s.str();
}
