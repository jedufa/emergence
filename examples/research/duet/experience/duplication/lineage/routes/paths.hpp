// The actual child and all four parental combinations. No score interventions.
using Signature=std::array<int,9>;
Signature profile(const Strand& s) {
    return {std::min(s.size,3),s.read(0),s.read(10),s.read(19),s.read(22),s.read(31),s.read(33),
            s.read(24),s.read(29)};
}
struct Routes : Spare {
    explicit Routes(const Spare& parent):Spare(parent) {
        frozen=true;
        pool=false;
        q={};
    }
    using Event=std::pair<Signature,Signature>;
    std::map<Event,std::array<long,2>> counts;
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& a=z.genes[z.by_id.at(e.parent_a_id)];
        const auto& b=z.genes[z.by_id.at(e.parent_b_id)];
        for (int i:{0,1}) for (int k:{0,1}) {
            auto left=profile(a.copy[i]),right=profile(b.copy[k]);
            const bool actual=(i==int(bits&1u) && k==int((bits>>1)&1u));
            if (actual) {
                assert(left==profile(z.genes[j].copy[0]));
                assert(right==profile(z.genes[j].copy[1]));
            }
            if (left>right) std::swap(left,right);
            auto& tally=counts[{left,right}];
            ++tally[0];
            tally[1]+=actual;
        }
    }
    void save(const std::string& path) {
        std::ofstream out(path);
        assert(out);
        out<<"left,right,available,realized\n";
        for (auto& [pair,tally]:counts) {
            for (const auto& strand:{pair.first,pair.second}) {
                for (int i=0;i<9;++i) {
                    if (i) out<<' ';
                    out<<strand[i];
                }
                out<<',';
            }
            out<<tally[0]<<','<<tally[1]<<'\n';
        }
        out.close();
        assert(out);
    }
};
