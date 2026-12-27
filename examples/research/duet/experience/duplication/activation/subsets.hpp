// Called only on the first action change. Private copies never enter the world.
{
    struct Difference { int side,unit; };
    std::vector<Difference> diffs;
    for (int a:{0,1}) {
        const auto& x=z.genes[j].copy[a];
        const auto& y=blank[j].copy[a];
        for (int i=0;i<x.size;++i)
            if (!std::equal(x.bases.begin()+length(i),x.bases.begin()+length(i+1),
                            y.bases.begin()+length(i))) diffs.push_back({a,i});
    }
    assert(!diffs.empty() && diffs.size()<=12);
    for (unsigned mask=0;mask<(1u<<diffs.size());++mask) {
        auto g=blank[j];
        for (unsigned ix=0;ix<diffs.size();++ix) if ((mask>>ix)&1u) {
            const auto [a,i]=diffs[ix];
            auto& target=g.copy[a].bases;
            const auto& from=z.genes[j].copy[a].bases;
            std::copy(from.begin()+length(i),from.begin()+length(i+1),target.begin()+length(i));
        }
        int v[7];
        scores(z,j,g,v);
        std::cerr<<act(v);
    }
    std::cerr<<'\n';
}
