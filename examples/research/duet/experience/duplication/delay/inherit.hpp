// Timings are inherited on the same physical strand as their weights.
using Timing=Circuit::Timing;
struct Clock {
    Timing side[2]{};
    int resolve(const Pair& g,int site) const {
        int d=0;
        const int sign=sgn(g.get(site));
        if (sign) for (int a:{0,1})
            if (sgn(g.copy[a].read(site))==sign) d=std::max(d,int(side[a][site]));
        return d;
    }
    void install(const Pair& g,Circuit& net,bool active) const {
        net.clear_timing();
        net.enabled=active;
        auto put_lag=[&](int site) {
            const int d=resolve(g,site);
            net.lag[site]=d;
            net.slots+=d;
        };
        for (int i=0;i<net.size();++i) {
            put_lag(input(i));
            if (extra::law) put_lag(rank(i));
            for (int j=0;j<i;++j) put_lag(link(i,j));
        }
        assert(net.slots<=54);
    }
};

struct Flow {
    long opportunities{},proposals{},eligible{},edits{},expressed{},inherited{};
    static int step(int d,bool up) { return clamp_int(d+(up ? 1 : -1),0,2); }
    // Return the altered site, if any. New sites are initially untimed.
    int pass(Timing& out,const Timing& source,const Strand& donor,const Strand& child,
             bool frozen,uint2 key,std::uint64_t id,int side) {
        out.fill(0);
        int sites[27],n=0;
        auto visit=[&](int k) {
            if (donor.read(k) && child.read(k)) {
                sites[n++]=k;
                out[k]=source[k];
                inherited+=out[k]>0;
            }
        };
        for (int i=0;i<std::min(donor.size,child.size);++i) {
            visit(input(i));
            if (extra::law) visit(rank(i));
            for (int j=0;j<i;++j) visit(link(i,j));
        }
        if (frozen) {
            assert(out==source);
            return -1;
        }
        ++opportunities;
        const auto r=counter_rng4x32(key,0x71d4a2u,id,side,0);
        if ((r.x&1023u)>=32u) return -1;
        ++proposals;
        if (!n) return -1;
        ++eligible;
        const int site=sites[high_product(r.y,unsigned(n))];
        int d=step(out[site],r.z&1u);
        if (d==out[site]) return -1;
        assert(std::abs(d-out[site])==1);
        ++edits;
        out[site]=d;
        return site;
    }
};
