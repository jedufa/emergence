// Independent raw 60-bit replay with both real-time death checks. No prefix reuse.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using Genome=std::uint64_t;
struct Row {
    int mask,belief;
    int edge[3][2];
};
std::array<Row,4> read(Genome g) {
    std::array<Row,4> rows{};
    for (int s=0;s<4;++s) {
        Row& r=rows[s];
        r.mask=(g>>(3*s))&7;
        for (int j=0;j<3;++j) for (int k=0;k<2;++k)
            r.edge[j][k]=(g>>(12+4*(3*s+j)+2*k))&3;
    }
    for (Row& r:rows) r.belief=r.mask!=rows[r.edge[1][0]].mask;
    return rows;
}

int main() {
    int ng,np,nw;
    if (!(std::cin>>ng>>np>>nw)) return 1;
    std::vector<Genome> genomes(ng);
    std::vector<std::pair<int,int>> prices(np);
    std::vector<std::string> worlds(nw);
    for (auto& g:genomes) std::cin>>g;
    for (auto& [h,w]:prices) std::cin>>h>>w;
    for (auto& s:worlds) {
        std::cin>>s;
        assert(s.size()==384);
    }
    for (Genome g:genomes) {
        auto rows=read(g);
        for (auto [h,w]:prices) {
            long long signed_count=0,correct=0,returns=0,hits=0,gathers=0,harmful=0;
            long long survived=0,ticks=0,writes=0,killed=0,extra=0,net=0;
            for (const auto& world:worlds) {
                int state=0,energy=1024;
                bool resume=false;
                for (auto v:world) {
                    const int j=(v-'0')/2;
                    const bool good=(v-'0')%2;
                    const int take=(rows[state].mask>>j)&1;
                    ++ticks;
                    signed_count+=j!=1;
                    correct+=(j!=1 && good==take);
                    returns+=resume;
                    hits+=resume && good==take;
                    resume=j==1;
                    gathers+=take;
                    harmful+=take && !good;
                    int prior=energy;
                    energy-=16*(1+take)+h;
                    if (take) energy+=good ? 128:-128;
                    extra+=h;
                    if (energy<=0) break;
                    int next=rows[state].edge[j][energy>prior];
                    if (rows[state].belief!=rows[next].belief) {
                        ++writes;
                        energy-=16*w;
                        extra+=16*w;
                        if (energy<=0) {
                            ++killed;
                            break;
                        }
                    }
                    state=next;
                }
                survived+=energy>0;
                net+=energy-1024;
            }
            std::cout<<nw<<' '<<survived<<' '<<ticks<<' '<<signed_count<<' '<<correct<<' '
                     <<returns<<' '<<hits<<' '<<gathers<<' '<<harmful<<' '<<writes<<' '
                     <<killed<<' '<<extra<<' '<<net<<'\n';
        }
    }
}
