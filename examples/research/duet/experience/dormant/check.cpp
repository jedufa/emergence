#include "graph.hpp"
using namespace dormant;

namespace {
void walk(const Circuit& net,int j,unsigned mask,unsigned& covered) {
    mask|=1u<<j;
    const auto& u=net.units.at(j);
    if (u.sense) covered|=mask;
    for (int k=u.begin;k<u.end;++k) walk(net,net.edges[k].from,mask,covered);
}
int paths(const Circuit& net) {
    unsigned used=0;
    for (int i=0;i<net.size();++i) {
        const auto& out=net.units.at(i).out;
        if (*std::min_element(out.begin(),out.end())!=*std::max_element(out.begin(),out.end()))
            walk(net,i,0,used);
    }
    return std::popcount(used);
}
}

int main() {
    std::mt19937 rng(8941021);
    for (int i=0;i<10000;++i) {
        Pair g;
        for (auto& s:g.copy) {
            s.reset(i==0 ? 0 : int(rng()%7));
            for (auto& v:s.bases) v=int(rng()%3)-1;
        }
        Circuit net;
        net.express(g,false);
        const int c=connected(net);
        assert(c==paths(net) && c>=net.depth() && c<=net.size());
    }
    Pair g;
    Circuit c;
    g.reset(6);
    auto& x=g.copy[0].bases;
    x[input(0)]=1;
    x[link(1,0)]=x[link(2,0)]=x[link(3,1)]=x[link(4,2)]=x[link(4,3)]=1;
    x[link(5,0)]=1;
    for (int k=0;k<kActions;++k) x[motor(4,k)]=1;
    c.express(g,false);
    assert(!connected(c)); // common offsets cannot change a choice
    x[motor(4,6)]=2;
    c.express(g,false);
    assert(c.depth()==4 && connected(c)==5 && paths(c)==5);
    g.copy[1].bases[link(4,2)]=-1;
    c.express(g,false);
    assert(connected(c)==4 && paths(c)==4); // the second branch cancelled
    return 0;
}
