// Diagnostic readout. The decoder uses only the existing current hidden vector.
// Its genotype-specific multipliers are fixed at entry or birth.
namespace readout {
enum Operation { history, wide, linear, reverse, single, operation_count };
constexpr int width=6;
using Vector=std::array<long,width>;

struct Reader {
    int degree{},one=-1;
    long divisor=1,scale{};
    Vector weights{};

    void compile(const Circuit& net,int period) {
        *this=Reader{};
        assert(net.size()<=width && period>=2 && period<=4);
        const int need=period+1;
        Vector wanted{};
        wanted[period-1]=1;
        wanted[period]=-1;
        Vector poly[width]{};
        int pivot[width+1]{};
        // poly[i] is the linear form of row i before clipping, newest first.
        for (int i=0;i<net.size();++i) {
            const auto& u=net.units[i];
            auto& row=poly[i];
            row[0]=u.sense;
            for (int k=u.begin;k<u.end;++k) {
                const auto& e=net.edges[k];
                assert(e.from<i);
                for (int t=1;t<width;++t) row[t]+=e.weight*poly[e.from][t-1];
            }
            int depth=width;
            while (depth && !row[depth-1]) --depth;
            // Each edge advances time by one. First increases in degree
            // therefore form a triangular basis for all available lags.
            assert(depth<=degree+1);
            if (depth>degree) pivot[++degree]=i;
            if (one<0 && depth==need) {
                bool exact=true;
                for (int t=0;t<width;++t) exact&=row[t]==row[period-1]*wanted[t];
                if (exact) { one=i; scale=row[period-1]; assert(scale); }
            }
        }
        if (degree<need) return;
        // Solve as integers. No fit to observations or to realized rewards.
        Vector residue=wanted;
        for (int k=need;k>=1;--k) {
            const int j=pivot[k];
            const long factor=poly[j][k-1],num=residue[k-1];
            divisor*=factor;
            for (int t=0;t<width;++t) {
                residue[t]=factor*residue[t]-num*poly[j][t];
                weights[t]*=factor;
            }
            weights[j]+=num;
        }
        assert(divisor);
        if (divisor<0) {
            divisor=-divisor;
            for (auto& x:weights) x=-x;
        }
        for (int t=0;t<width;++t) {
            long sum=0;
            for (int i=0;i<width;++i) sum+=weights[i]*poly[i][t];
            assert(!residue[t] && sum==divisor*wanted[t]);
        }
    }

    long numerator(const Circuit& net,bool single_only) const {
        if (single_only) return (scale>0 ? 1L : -1L)*net.h.at(one);
        long value=0;
        for (int j=0;j<net.size();++j) value+=weights[j]*net.h[j];
        return value;
    }
};

struct Totals {
    long targets{},wide{},linear{},single{};
    void count(const Circuit& net,const Reader& reader,int need) {
        ++targets;
        wide+=net.size()>=need;
        linear+=reader.degree>=need;
        single+=reader.one>=0;
    }
    void emit() const {
        for (long x:{targets,wide,linear,single}) std::cout<<','<<x;
    }
};
struct Readout : functional::Probe {
    explicit Readout(const Spare& parent,const Habitat& field,int a)
        :functional::Probe(parent,field,functional::intact),op(a),period(field.delay),need(period+1) {}
    const int op,period,need;
    Reader decoder[kCapacity]{};
    Totals start{},experienced{},end{};
    long eligible_changes{},changed_signs{},checks{};
    void prepare(const Arena& z,int j) {
        if (target[j]) decoder[j].compile(z.net[j],period);
    }
    void setup(Arena& z) {
        initialize(z);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && target[j]) {
            prepare(z,j);
            const auto& r=decoder[j];
            start.count(z.net[j],r,need);
            if (env.seed==3957669562u && op==history) {
                std::cout<<"reader,"<<period<<','<<z.w.ids()[j]<<','<<z.net[j].size()<<','
                         <<r.degree<<','<<r.one<<','<<r.scale<<','<<r.divisor;
                for (long x:r.weights) std::cout<<','<<x;
                std::cout<<'\n';
            }
        }
        assert(start.targets==137);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        functional::Probe::birth(z,j,e,key);
        prepare(z,j);
    }
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && target[j] && z.record[j].age>=6) {
            const auto& r=decoder[j];
            const auto& net=z.net[j];
            experienced.count(net,r,need);
            if ((op==wide && net.size()<need) ||
                ((op==linear || op==reverse) && r.degree<need) ||
                (op==single && r.one<0)) continue;
            int sign;
            if (op==history || op==wide) {
                sign=sgn(z.record[j].back(period)-z.record[j].back(need));
            } else {
                const long value=r.numerator(net,op==single);
                const long divisor=op==single ? (r.scale<0 ? -r.scale : r.scale) : r.divisor;
                sign=(value>0)-(value<0);
                if (op==reverse) sign=-sign;
                // This independent check can only abort. History cannot
                // select a readout, make a correction or influence eligibility.
                if (value!=divisor*(z.record[j].back(period)-z.record[j].back(need))) {
                    std::cerr<<"inexact hidden readout "<<period<<' '<<op<<' '<<env.seed<<' '
                             <<z.w.header()[kNextAbsoluteTick]<<' '<<z.w.ids()[j]<<'\n';
                    std::abort();
                }
                ++checks;
            }
            ++eligible_changes;
            const int old=sgn(net.h[2]);
            changed_signs+=sign!=old;
            auto* p=scores+j*kActions;
            int before[kActions];
            std::copy_n(p,kActions,before);
            change_sign(z,j,old,sign,p);
            changed_scores+=!std::equal(before,before+kActions,p);
        }
        Watch::charge(z,key,scores);
    }
    void after(Arena&,std::uint64_t) {}
};
void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Readout>(parent,env,op);
    w->setup(*z);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j) && w->target[j])
        w->end.count(z->net[j],w->decoder[j],w->need);
    std::cout<<"result,"<<env.delay<<','<<env.seed<<','<<op;
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                 w->eligible_changes,w->changed_signs,w->changed_scores,w->checks}) std::cout<<','<<x;
    w->start.emit();
    w->experienced.emit();
    w->end.emit();
    std::cout<<'\n';
    std::cout.flush();
    snapshot(*z,base+"."+std::to_string(env.delay)+"."+std::to_string(env.seed)+"."+std::to_string(op));
}
} // namespace readout
