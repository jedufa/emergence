// Disposable transformed recurrence build; no live-world changes.
#include "../../experience/duplication/recurrence/experiment.cpp"

int main() {
    unsigned seed;
    int n0,n1, gain, latest, sequence;
    while (std::cin>>seed>>n0>>n1>>gain>>sequence) {
        growth::Pair g;
        int n=std::max(n0,n1);
        assert(n>0 && n<=6 && n0>=0 && n1>=0 && sequence>=0 && sequence<3);
        for (int s=0;s<2;++s) {
            g.copy[s].reset(s ? n1 : n0);
            for (auto& b:g.copy[s].bases) { int v; std::cin>>v; assert(v>=-3 && v<=3); b=v; }
        }
        growth::Values prefix(n);
        for (auto& v:prefix) std::cin>>v;
        int h[7], base[7], inputs[64];
        for (auto& v:h) std::cin>>v;
        for (auto& v:base) std::cin>>v;
        for (auto& v:inputs) std::cin>>v;
        assert(std::cin);
        for (int regime=0;regime<3;++regime) {
            diagonal::enabled=regime!=1;
            growth::Circuit a,b;
            a.express(g,false); b.express(g,false);
            a.h=b.h=prefix;
            for (int k=0;k<7;++k) {
                a.step(h[k],growth::limit); b.step(h[k ? k : 1],growth::limit);
            }
            if (regime==2) {
                std::fill(a.h.begin(),a.h.end(),0);
                b.h=a.h;
            }
            for (int gap=0;gap<=64;++gap) {
                if (gap) {
                    a.step(inputs[gap-1],growth::limit);
                    b.step(inputs[gap-1],growth::limit);
                }
                if (gap!=0 && gap!=1 && gap!=6 && gap!=18 && gap!=19 && gap!=20 && gap!=32 && gap!=64) continue;
                int v[7],w[7],x[7],y[7];
                a.scores(a.h.data(),gain,v); b.scores(b.h.data(),gain,w);
                for (int k=0;k<7;++k) { x[k]=base[k]+v[k]; y[k]=base[k]+w[k]; }
                auto choose=[](const int* s) { return std::max_element(s,s+7)-s; };
                std::cout<<seed<<','<<sequence<<','<<regime<<','<<gap;
                for (const auto& state:{a.h,b.h})
                    for (int z:state) std::cout<<','<<z;
                for (const auto* score:{v,w})
                    for (int k=0;k<7;++k) std::cout<<','<<score[k];
                std::cout<<','<<choose(x)<<','<<choose(y)<<'\n';
            }
        }
    }
}
