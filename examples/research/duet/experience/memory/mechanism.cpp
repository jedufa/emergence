#include "cell.hpp"
#include <sstream>

int main() {
    using namespace memory;
    static_assert(n==2);
    // Construct a donor that died during a productive last source interval.
    // The donor report retains those events. A host that never ran has none.
    {
        auto extinct=std::make_unique<State>(1050000013,Env{1,1,1,96});
        extinct->w.header()[kActiveCount]=0;
        extinct->m.births=7;
        extinct->m.breeders=3;
        extinct->m.mutations=5;
        std::ostringstream result;
        auto* stdout_buffer=std::cout.rdbuf(result.rdbuf());
        Totals source{};
        source.ticks=19;
        source.emit(*extinct,true);
        Totals host{};
        host.emit(*extinct,true);
        std::cout.rdbuf(stdout_buffer);
        auto rows=result.str();
        assert(rows.starts_with(",0,7,3,5,19,"));
        assert(rows.substr(rows.find('\n')+1).find_first_not_of(",0\n")==std::string::npos);
        assert(extinct->m.births==7);
    }
    Config net{1023,0,0,1,1,2,7,1,1};
    for (int i=0;i<2;++i) {
        const int j=1-i;
        Agent a{};
        auto& g=a.g;
        assert(net.next(g,Hidden{},62)==Hidden{});
        assert(differences(net,g)==Channels{});
        g.copy[0][j]=-2;
        g.copy[1][i]=1;
        g.copy[0][rec+i*n+j]=3;
        assert(net.incoming(g,i,j)==0);  // equal ranks
        g.copy[1][n+i]=1;
        assert(net.incoming(g,i,j)==1 && net.incoming(g,j,i)==0);
        const auto d=differences(net,g);
        assert(d[i] && !d[j]);
        for (int first:{1,30,61,512,1023}) {
            for (int last:{1,24,64,1000}) {
                History h{};
                a.h={};
                h.save(a.h,first,0);
                a.h=net.next(g,a.h,first);
                h.save(a.h,last,0);
                a.h=net.next(g,a.h,last);
                assert(a.h[i]==last-first && a.h[j]==-last);
                assert(flatten(net,a,h,preserve_delta)==a.h);
                assert(flatten(net,a,h,disable_delta)==h.replay(net,g,last,normal));
                assert(h.replay(net,g,last,normal)==flatten(net,a,h,all_flat));
                assert(h.replay(net,g,first,disconnect)[i]==last);
            }
        }
        // Energy above the bound breaks literal numerical subtraction.
        auto clipped=net.next(g,net.next(g,Hidden{},1050),1051);
        assert(clipped[i]!=1);
        g.copy[1][i]=-1;
        assert(differences(net,g)==Channels{});
    }
}
