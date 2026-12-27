// Private newborn observer for the six-row, index-ordered study.
using Marks=std::bitset<length(6)>;
struct Descent {
    Marks side[2]{};
    int twin=-1;
    bool any() const { return side[0].any() || side[1].any(); }
};

struct Spare : Watch {
    using Watch::Watch;
    int mode{};  // 0 blank, 1 copy, 2 independent signs
    bool frozen{};
    Descent family[kCapacity]{};
    long eligible{},populated{},placed{},inherited{},lost{},twin_checks{},donated{};
    long first_mark{},first_inherited{},first_open{};
    long audited_births{};

    // Every new nonzero entry carries a marker until that value changes.
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        auto& g=z.genes[j];
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        auto& child=family[j];
        child={};
        assert(!z.rule.by_rank && !z.rule.duplicate && g.size()<=6);
        for (int a:{0,1}) {
            const int p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int which=(bits>>a)&1u;
            assert(j!=p);
            const auto& donor=z.genes[p].copy[which];
            auto& out=g.copy[a];
            auto& m=child.side[a];
            m=family[p].side[which];
            const int n=donor.size;
            if (frozen) {
                assert(out.size==n && out.bases==donor.bases);
                for (int k=0;k<states;++k)
                    assert(g.silent[k][a]==z.genes[p].silent[k][which]);
                continue;
            }
            if (m.any()) {
                donated+=m.count();
                for (int i=0;i<length(n);++i) if (m[i]) {
                    assert(donor.read(i));
                    if (donor.read(i)!=out.read(i)) { m.reset(i); ++lost; }
                }
                inherited+=m.count();
                if (m.any() && !first_inherited) first_inherited=tick;
            }
            if (out.size!=n+1 || !n || g.copy[1-a].size>n) continue;
            ++eligible;
            const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
            const int src=int(high_product(draw.y,unsigned(n)));
            assert((draw.x&1023u)<unsigned(z.rule.grow) && src<n);
            for (int i=length(n);i<length(n+1);++i) assert(!g.get(i));
            if (!mode) continue;
            auto place=[&](int site,int value) {
                if (!value) return;
                assert(abs(value)==1 && !out.read(site) && !m[site]);
                if (mode==2)
                    value=(counter_rng32(key,0x71d376u,e.agent_id,a,site)&1u) ? 1 : -1;
                out.bases[site]=Allele(value);
                m.set(site);
                ++placed;
            };
            const long start=placed;
            place(input(n),sgn(g.get(input(src))));
            for (int k=0;k<src;++k) place(link(n,k),g.edge(src,k,false));
            if (start!=placed) {
                ++populated;
                if (!first_mark) first_mark=tick;
            }
            // No current output and no edge back to any pre-existing unit.
            for (int k=0;k<kActions;++k) assert(!g.get(motor(n,k)));
            for (int k=0;k<n;++k) assert(!g.edge(k,n,false));
            if (mode==1) {
                child.twin=src;
                assert(sgn(g.get(input(n)))==sgn(g.get(input(src))));
                for (int k=0;k<=n;++k) assert(g.edge(n,k,false)==g.edge(src,k,false));
            }
            z.net[j].express(g,false);
        }
        if (frozen) ++audited_births;
        if (child.any() && !first_open && !frozen) {
            for (int row=0;row<g.size();++row) {
                bool marked=false;
                for (int k=length(row);k<length(row+1);++k)
                    marked|=child.side[0][k] || child.side[1][k];
                if (marked) for (int k=1;k<kActions;++k)
                    if (g.get(motor(row,k))!=g.get(motor(row,0))) first_open=tick;
            }
        }
        Watch::birth(z,j,e,key);
    }

    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Watch::value(z,j,row,key,action,bad);
        if (family[j].twin>=0) {
            const auto& h=z.net[j].h;
            assert(mode==1 && h[family[j].twin]==h.back());
            ++twin_checks;
        }
    }

    long remove(Arena& z) {
        long removed=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && family[j].any()) {
            auto& g=z.genes[j];
            for (int a:{0,1}) {
                auto& s=g.copy[a];
                const auto& m=family[j].side[a];
                for (int i=0;i<int(m.size());++i) if (m[i]) {
                    assert(i<length(s.size) && s.read(i));
                    ++removed;
                    s.bases[i]=0;
                }
            }
            family[j]={};
            auto& net=z.net[j];
            net.express(g,false);
            z.record[j].replay(net,limit,net.h.data(),128);
        }
        return removed;
    }
};
