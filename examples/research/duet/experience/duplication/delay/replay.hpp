// Independent time-indexed reconstruction. Row updates are indexed 1..n.
// Row 0 in the time dimension is the empty initial state. Each graph path
// crosses at most six units, each consuming at most three updates.
void replay(const Circuit& net,const Trace& t,int* out,int cut=0,bool flat=false) {
    const bool delay=!flat && net.enabled && net.slots;
    const int steps=std::min(t.age,(delay ? 3 : 1)*net.size());
    int past[19][6];
    std::fill_n(past[0],net.size(),0);
    for (int u=1;u<=steps;++u) {
        const int age=steps-u+1;
        auto read=[&](int site,bool aux) {
            int k=age+(delay ? net.lag[site] : 0);
            if (k>t.age) return 0;
            if (k==cut && aux==bool(extra::law)) k=1;
            return aux ? t.aux_back(k) : t.back(k);
        };
        for (int i=0;i<net.size();++i) {
            const auto& row=net.units[i];
            int value=row.sense*read(input(i),false)+row.extra_sense*read(rank(i),true);
            for (int k=row.begin;k<row.end;++k) {
                const auto& edge=net.edges[k];
                const int prev=u-1-(delay ? net.lag[link(i,edge.from)] : 0);
                if (prev>0) value+=edge.weight*past[prev][edge.from];
            }
            past[u][i]=clamp_int(value,-limit,limit);
        }
    }
    std::copy_n(past[steps],net.size(),out);
}

struct Census {
    long slots{},carriers{},paths{},responsive{};
    void add(const Circuit& net,int target) {
        slots+=net.slots;
        carriers+=net.slots>0;
        bool path=false,signal=false;
        bool connected[6][19]{};
        int coeff[6][19]{};
        auto delay=[&](int site) { return net.enabled ? net.lag[site] : 0; };
        for (int i=0;i<net.size();++i) {
            const auto& r=net.units[i];
            int d=1+delay(extra::law ? rank(i) : input(i));
            coeff[i][d]=extra::law ? r.extra_sense : r.sense;
            connected[i][d]=coeff[i][d]!=0;
            for (int k=r.begin;k<r.end;++k) {
                const auto& edge=net.edges[k];
                int shift=1+delay(link(i,edge.from));
                for (int a=1;a<=target-shift;++a) {
                    connected[i][a+shift]|=connected[edge.from][a];
                    coeff[i][a+shift]+=edge.weight*coeff[edge.from][a];
                }
            }
            for (int a=1;a<kActions;++a) if (r.out[a]!=r.out[0]) {
                path|=connected[i][target];
                signal|=coeff[i][target]!=0;
            }
        }
        // Real queues, initialized from rest, must agree with the polynomial.
        Circuit pulse=net;
        for (auto& pair:pulse.queue) pair[0]=pair[1]=0;
        std::fill(pulse.h.begin(),pulse.h.end(),0);
        for (int d=1;d<=target;++d) {
            pulse.advance(d==1 && !extra::law,limit,d==1 && extra::law);
            for (int i=0;i<net.size();++i) assert(pulse.h[i]==coeff[i][d]);
        }
        assert(!signal || path);
        paths+=path;
        responsive+=signal;
    }
};
