#define RELAY_TEST
#include "world.cpp"

// Synthetic mutation and propagation checks. No simulated origin.
int main() {
    Pair pair;
    pair.reset(1);
    auto& a=pair.copy[0];
    a.bases[input(0)]=1;
    for (int n=1;n<12;++n) {
        const auto before=a.bases;
        a.edit(n+1);
        assert(connect(a,n));
        assert(std::equal(before.begin(),before.end(),a.bases.begin()));
        for (int k=length(n);k<length(n+1);++k)
            assert(a.bases[k]==(k==link(n,n-1)));
        assert(!pair.edge(n-1,n,false) && pair.edge(n,n-1,false)==1);
    }
    const auto full=a.bases;
    assert(!connect(a,12) && a.bases==full);  // blocked addition
    for (int n=12;n>7;--n) {
        a.edit(n-1);
        const auto reduced=a.bases;
        assert(!connect(a,n) && a.bases==reduced);
    }
    Circuit net;
    net.express(pair,false);
    assert(net.size()==7 && net.depth()==0); // still motor silent
    for (int t=1;t<=7;++t) {
        net.step(t==1 ? 1 : -1,1023);
        assert(net.h[6]==(t<7 ? 0 : 1));
        int score[kActions];
        net.scores(net.h.data(),96,score);
        for (int v:score) assert(!v);
    }
    // A hypothetical later point edit makes the seven-position path readable.
    a.bases[motor(6,5)]=1;
    net.express(pair,false);
    assert(net.depth()==7);
    for (int x:net.h) assert(!x);
}
