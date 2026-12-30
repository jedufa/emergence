// Signed substitution and exact projection for query decisions.
// Included inside namespace detached. Raw states remain the execution model.
struct Projection {
    struct Expr {
        int input{};
        H weight{};
        bool equals(const Expr& other,int d) const {
            if (input!=d*other.input) return false;
            for (int j=0;j<6;++j) if (weight[j]!=d*other.weight[j]) return false;
            return true;
        }
    };
    struct Range { int lo{},hi{}; };
    using Box=array<Range,6>;
    array<Expr,6> rule{};
    array<Scores,6> vote{};
    H rep{}, direction{};
    int active{}, direct{}, retained{};
    string aliases;
    static Range image(const Expr& e,const Box& h,int low,int high) {
        int lo=e.input*(e.input<0?high:low), hi=e.input*(e.input<0?low:high);
        for (int j=0;j<6;++j) {
            int w=e.weight[j];
            lo+=w*(w<0?h[j].hi:h[j].lo);
            hi+=w*(w<0?h[j].lo:h[j].hi);
        }
        return {clamp(lo,-1023,1023),clamp(hi,-1023,1023)};
    }
    void reduce(const Circuit& a,const Pair& start) {
        for (int i=0;i<a.n;++i) {
            Expr e{a.sense[i]};
            for (int j=0;j<i;++j) e.weight[rep[j]]+=a.edge[i][j]*direction[j];
            if (e.equals(Expr{},1) && !start[0][i] && !start[1][i]) {
                aliases+='0';
                continue;
            }
            for (int k=0;k<i && !direction[i];++k) if (active&(1<<k)) {
                for (int d:{-1,1}) {
                    if (start[0][i]!=d*start[0][k] || start[1][i]!=d*start[1][k]) continue;
                    auto candidate=e;
                    candidate.weight[k]+=d*a.edge[i][i];
                    if (candidate.equals(rule[k],d)) {
                        direction[i]=d;
                        rep[i]=k;
                        break;
                    }
                }
            }
            if (!direction[i]) {
                direction[i]=1;
                rep[i]=i;
                active|=1<<i;
                e.weight[i]=a.edge[i][i];
                rule[i]=e;
            }
            aliases+=char((direction[i]>0?'A':'a')+rep[i]);
            for (int k=0;k<7;++k) vote[rep[i]][k]+=direction[i]*a.vote[i][k];
        }
    }
    Box enclosure(const Pair& start) const {
        Box z{};
        for (int i=0;i<6;++i) if (active&(1<<i)) {
            auto& w=z[i];
            w={min(start[0][i],start[1][i]),max(start[0][i],start[1][i])};
            for (;;) {
                auto p=image(rule[i],z,12,84);
                if (w.lo<=p.lo && p.hi<=w.hi) break;
                w={min(w.lo,p.lo),max(w.hi,p.hi)};
            }
        }
        return z;
    }
    // A coordinate is irrelevant iff holding every other sign fixed, changing
    // that coordinate alone cannot change the argmax. Test all signs in the box.
    void support(const Circuit& a,const Box& h) {
        H origin{}, stride{}, length{};
        int size=1;
        for (int i=0;i<6;++i) {
            origin[i]=signof(h[i].lo);
            length[i]=signof(h[i].hi)-origin[i]+1;
            stride[i]=size;
            size*=length[i];
        }
        array<int,729> labels{};
        for (int z=0;z<size;++z) {
            Scores v=a.base;
            H offset{}, raw{};
            for (int i=0;i<6;++i) {
                offset[i]=(z/stride[i])%length[i];
                int x=origin[i]+offset[i];
                for (int k=0;k<7;++k) v[k]+=x*vote[i][k];
            }
            // Reconstruct a signed assignment in native row order.
            for (int i=0;i<6;++i)
                raw[i]=direction[i]*(origin[rep[i]]+offset[rep[i]]);
            check(a.score(raw)==v,"projected sign votes");
            labels[z]=win(v);
            for (int i=0;i<6;++i)
                if (offset[i] && labels[z]!=labels[z-offset[i]*stride[i]]) direct|=1<<i;
        }
    }
    Projection(const Circuit& a,const Program& p,const Pair& start) {
        reduce(a,start);
        auto box=enclosure(start);
        for (auto& cue:p.cues) {
            auto h=box;
            for (int x:cue.x) {
                auto old=h;
                for (int i=0;i<6;++i) h[i]=image(rule[i],old,x,x);
            }
            support(a,h);
        }
        retained=direct;
        for (int i=5;i>=0;--i) if (retained&(1<<i))
            for (int j=0;j<i;++j) if (rule[i].weight[j]) retained|=1<<j;
        check(!(retained&~active),"projection closure");
    }
};

Pair project(Pair p,int kept) {
    for (int i=0;i<6;++i) if (!(kept&(1<<i))) p[0][i]=p[1][i]=0;
    return p;
}
