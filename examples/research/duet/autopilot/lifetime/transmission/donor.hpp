// Included inside Pedigree only in the disposable test build.
std::ofstream flow;
std::map<std::pair<std::string,std::string>,int> registry;
std::array<std::uint64_t,2> labels[kCapacity]{};

static std::string sequence(const Strand& strand) {
    std::string value="s";
    assert(int(strand.bases.size())==length(strand.size));
    for (int x:strand.bases) {
        assert(-3<=x && x<=3);
        value.push_back(char('3'+x));
    }
    return value;
}

int pairing(const Arena& z,int j) {
    const auto& g=z.genes[j];
    const auto key=std::make_pair(sequence(g.copy[0]),sequence(g.copy[1]));
    auto [it,new_pair]=registry.emplace(key,int(registry.size()));
    const int id=it->second;
    if (new_pair) {
        flow<<"G "<<id<<' '<<key.first<<' '<<key.second<<' '<<z.env.gain;
        // Score on a copy. No input, random choice or hidden value
        // returns to the evolving population.
        for (int word=0;word<16;++word) {
            auto net=z.net[j];
            std::fill(net.h.begin(),net.h.end(),0);
            for (int bit=3;bit>=0;--bit)
                net.step((word>>bit)&1 ? 84 : 12,limit);
            int offsets[kActions];
            net.scores(net.h.data(),z.env.gain,offsets);
            for (int k=1;k<kActions;++k) flow<<' '<<offsets[k]-offsets[0];
        }
        flow<<'\n';
    }
    return id;
}

void checkpoint(const Arena& z,std::string name,int j) {
    const auto uid=member[j].uid;
    if (name=="entry") {
        labels[j]={2*uid,2*uid+1};
        const int id=pairing(z,j);
        flow<<"E "<<uid<<' '<<id<<'\n';
    } else if (name=="endpoint" || name=="last") {
        // The early loss has no entry label and no frozen descendants.
        if (registry.empty()) return;
        flow<<"L "<<uid<<' '<<labels[j][0]<<' '<<labels[j][1]<<'\n';
    }
}

void transmit(const Arena& z,int j,int a,int b,unsigned bits) {
    for (int i=0;i<2;++i) {
        const auto donor=(bits>>i)&1u;
        const int p=i ? b : a;
        const auto& original=z.genes[p].copy[donor];
        const auto& received=z.genes[j].copy[i];
        assert(received.bases==original.bases && received.size==original.size);
        labels[j][i]=labels[p][donor];
        assert(labels[j][i]!=0);
    }
    const int id=pairing(z,j);
    flow<<"B "<<member[j].uid<<' '<<member[a].uid<<' '<<member[b].uid<<' '
        <<(bits&3u)<<' '<<id<<' '<<labels[j][0]<<' '<<labels[j][1]<<'\n';
}
