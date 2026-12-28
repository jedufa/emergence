// Used only by the observer replay. The actual choice has already been made.
bool seen[2][2]{};
std::ofstream selected;
void capture(const Arena& z,int j,const std::uint8_t* sites,uint2 key,
             const Clock& gene,int action,bool cut_changed,bool late) {
    if (seen[late][0] && (!cut_changed || seen[late][1])) return;
    seen[late][0]=true;
    if (cut_changed) seen[late][1]=true;
    assert(!(memory::mask & kRandomTies));
    const auto& net=z.net[j];
    const auto& t=z.record[j];
    auto& out=selected;
    out<<"{\"tick\":"<<field<std::uint64_t>(sites,kHeaderOffset)[kNextAbsoluteTick]
       <<",\"slot\":"<<j<<",\"agent\":"<<field<std::uint64_t>(sites,kAgentIdOffset)[j]
       <<",\"age\":"<<t.age<<",\"gain\":"<<z.env.gain;
    auto vector=[&](const char* name,int n,auto read) {
        out<<",\""<<name<<"\":[";
        for (int i=0;i<n;++i) {
            if (i) out<<',';
            out<<int(read(i));
        }
        out<<']';
    };
    for (int a:{0,1}) {
        const auto& strand=z.genes[j].copy[a];
        vector(a ? "B" : "A",length(strand.size),[&](int i){return strand.read(i);});
        vector(a ? "DB" : "DA",length(strand.size),[&](int i){return gene.side[a][i];});
    }
    const int n=std::min(t.age,18);
    vector("energy",n,[&](int i){return t.back(n-i);});
    vector("harvest",n,[&](int i){return t.aux_back(n-i);});
    controller_action(sites,j,memory::mask,key,0,nullptr);
    vector("native",kActions,[&](int i){return native_score[i];});
    for (int k=0;k<3;++k) {
        int v[6],s[kActions];
        replay(net,t,v,k==1 ? (extra::law ? 3 : 4) : 0,k==2);
        net.scores(v,z.env.gain,s);
        const int chosen=controller_action(sites,j,memory::mask,key,0,s);
        if (!k) assert(chosen==action);
        if (k==1) assert((chosen!=action)==cut_changed);
        if (k==2) assert(chosen!=action);
        vector(k==0 ? "states" : k==1 ? "cut_states" : "flat_states",
               net.size(),[&](int i){return v[i];});
        vector(k==0 ? "votes" : k==1 ? "cut_votes" : "flat_votes",
               kActions,[&](int i){return s[i];});
        out<<",\""<<(k==0 ? "choice" : k==1 ? "cut_choice" : "flat_choice")<<"\":"<<chosen;
    }
    out<<"}\n";
    assert(out);
}
