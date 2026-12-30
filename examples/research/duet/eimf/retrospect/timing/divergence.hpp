// Follow-up on the two endpoint-count discrepancies. Record every choice
// through the first different one. Preview food on a detached RNG copy.
struct Observation {
    int tick, slot, id, cue, sign, energy, state, gather, net, next;
};
struct Relative { int parent, born; Cell baby; };
struct Trace {
    std::map<int,Relative> lineage;
    std::vector<Observation> rows;
    Endpoint endpoint;
};

Trace observe(Pool p, Streams s, const Gain& g, Word word) {
    introduce(p,common_slot,g,word);
    Trace trace;
    trace.lineage[-1]={0,p.tick,p.cells[common_slot]};
    trace.rows.reserve(N*follow);
    Batch b;
    for (int t=0; t<follow && p.live; ++t) {
        Pool old=p;
        Random food=s.food;
        b.nk=b.nf=0;
        decide(p,s,b,nullptr);
        int k=0;
        for (int j=0; j<N; ++j) {
            const Cell& x=old.cells[j];
            if (x.energy<=0) continue;
            const Cell& y=p.cells[j];
            int cue=0;
            if (!x.gap) {
                cue=2*food(2)-1;
                bool gap=food(5)==0;
                assert(y.gap==gap);
            }
            int bit=3*x.state+1+cue;
            int gather=(x.g>>bit)&1;
            int net=-1-gather+gather*(y.sign==cue?8:-8);
            int birth=x.energy+net>=128;
            assert(y.energy==x.energy+net-64*birth);
            trace.rows.push_back({p.tick,j,old.ids[j],cue,y.sign,x.energy,
                                  x.state,gather,net,y.energy>0 ? y.state : -1});
            if (birth) {
                const auto& baby=b.kids[k++];
                if (baby.mark&kin) trace.lineage[baby.id]={old.ids[j],p.tick,baby.cell};
            }
        }
        assert(k==b.nk && s.food.core==food.core);
        place(p,s,b);
    }
    trace.endpoint=p.measure();
    return trace;
}

void explain(const std::array<Arrival,2>& arrivals, int regime, int r) {
    const auto& p=arrivals[0].anchor.pool;
    const auto s=transplant_stream(r);
    Gain g;
    g.baby={arrivals[0].newborn.g,1,regime};
    Word first=arrivals[0].newborn.g, second=arrivals[1].newborn.g;
    const auto left=observe(p,s,g,first);
    const auto right=observe(p,s,g,second);
    std::size_t n=0;
    for (;; ++n) {
        const auto& a=left.rows.at(n);
        const auto& b=right.rows.at(n);
        assert(std::tie(a.tick,a.slot,a.id,a.cue,a.sign,a.energy)==
               std::tie(b.tick,b.slot,b.id,b.cue,b.sign,b.energy));
        if (a.gather!=b.gather) break;
    }
    int actor=left.rows[n].id;
    std::vector<int> family;
    for (int id=actor; id; id=left.lineage.at(id).parent) family.push_back(id);
    std::vector<std::size_t> decisions;
    std::size_t split=left.rows.size();
    for (std::size_t i=0; i<=n; ++i) if (left.rows[i].id==actor) {
        decisions.push_back(i);
        const auto& a=left.rows[i];
        const auto& b=right.rows[i];
        if (a.state==b.state && a.next!=b.next) split=i;
    }
    // Exchange just the two-bit successor used at the most recent
    // equal-state split. Keep all other bits and the stream start.
    const auto& a=left.rows.at(split);
    assert(a.net>0 && split<n);
    int offset=14+4*(3*a.state+1+a.cue);
    Word delta=(first^second)&(Word(3)<<offset);
    assert(delta);
    auto swap_a=outcome(p,s,common_slot,g,first^delta);
    auto swap_b=outcome(p,s,common_slot,g,second^delta);
    std::cout << "X " << r << ' ' << regime << ' ' << n << ' ' << family.size()
              << ' ' << decisions.size() << ' ' << offset << left.endpoint << right.endpoint
              << swap_a << swap_b << '\n';
    for (auto it=family.rbegin(); it!=family.rend(); ++it) {
        const auto& x=left.lineage.at(*it);
        const auto& y=right.lineage.at(*it);
        assert(x.parent==y.parent && x.born==y.born && x.baby.sign==y.baby.sign &&
               x.baby.rule==y.baby.rule && (x.baby.g^y.baby.g)==(first^second));
        std::cout << "L " << *it << ' ' << x.parent << ' ' << x.born << ' '
                  << x.baby.g << ' ' << y.baby.g << ' ' << x.baby.sign << ' '
                  << x.baby.rule << '\n';
    }
    for (auto i:decisions) {
        const auto& x=left.rows[i];
        const auto& y=right.rows[i];
        std::cout << "U " << x.tick << ' ' << x.slot << ' ' << x.cue << ' ' << x.sign
                  << ' ' << x.energy << ' ' << x.state << ' ' << y.state << ' ' << x.gather
                  << ' ' << y.gather << ' ' << x.net << ' ' << y.net << ' ' << x.next
                  << ' ' << y.next << '\n';
    }
}
