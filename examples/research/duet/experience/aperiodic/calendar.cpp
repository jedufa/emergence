// Independent dense recurrence versus the simulator's lazy per-site state.
#include "environment.hpp"

namespace {
struct Totals {
    long observations{},bad{},even{},x[3]{},y[3]{},xy[3]{},n[3]{};
    long pn{},np{},pn_bad{},np_bad{};
    void add(const std::vector<unsigned>& q,int start,int end,int risk) {
        for (int i=start;i<end;++i) {
            const bool a=q[i]<unsigned(risk);
            if (i>=start+2) {
                const bool recent=q[i-1]<unsigned(risk), earlier=q[i-2]<unsigned(risk);
                if (!earlier && recent) { ++pn; pn_bad+=a; }
                if (earlier && !recent) { ++np; np_bad+=a; }
            }
            ++observations;
            bad+=a;
            even+=a && !(i%2);
            for (int k=0;k<3 && i>start+k;++k) {
                const bool b=q[i-k-1]<unsigned(risk);
                ++n[k];
                x[k]+=a;
                y[k]+=b;
                xy[k]+=a && b;
            }
        }
    }
    void emit(const char* label) const {
        std::cout << label << ',' << observations << ',' << bad << ',' << even;
        for (int k=0;k<3;++k)
            std::cout << ',' << n[k] << ',' << x[k] << ',' << y[k] << ',' << xy[k];
        std::cout << ',' << pn << ',' << pn_bad << ',' << np << ',' << np_bad << '\n';
    }
};
}

int main() {
    unsigned seed;
    Totals source[2],independent[2],continuation;
    while (std::cin>>seed) {
        for (int mode:{0,1}) for (bool future:{false,true}) {
            const auto regime=mode ? Timing::two : Timing::one;
            Irregular all(seed,regime,future),sparse(seed,regime,future);
            const int duration=future ? 14400 : mode ? 72000 : 57600;
            const int start=future ? 57600 : 0;
            const unsigned domain=future ? 0x71d2a1u : 0x71d2a0u;
            std::vector<unsigned> q(duration+128);
            for (int site=0;site<=915;site+=61) {
                for (int j=0;j<int(q.size());++j) {
                    const unsigned v=counter_rng32({seed,1u},domain,site,j,0);
                    const int u=v%32;
                    if (j>=2 && u>=4) q[j]=q[j-1-(mode && u>4)];
                    else q[j]=(v/32)%1024;
                    if (j<128) continue;
                    const int t=start+j-128;
                    assert(all.at(site,t)==q[j]);
                    assert(all.spoiled(site,t,t<57600?144:384)==(q[j]<(t<57600?144u:384u)));
                    if ((t+site)%67==0 || j+1==int(q.size()))
                        assert(sparse.at(site,t)==q[j]);
                }
                (future ? independent : source)[mode].add(q,128,128+(future?14400:57600),
                                                         future?384:144);
                if (!future && mode) continuation.add(q,128+57600,128+72000,384);
            }
        }
    }
    if (!std::cin.eof()) return 2;
    source[0].emit("mild_one");
    source[1].emit("mild_two");
    continuation.emit("continuing_two");
    independent[0].emit("fresh_one");
    independent[1].emit("fresh_two");
    return std::cout.flush() ? 0 : 1;
}
