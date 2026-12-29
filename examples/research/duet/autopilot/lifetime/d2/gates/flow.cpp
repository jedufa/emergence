// Forward probability under single, symmetric, bounded mutation proposals.
// Every rejected, out-of-bounds or unaccepted neutral edit leaves mass in place.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int size=177147, zero=(size-1)/2;
constexpr std::array<int,8> times{0,1,4,16,64,256,1024,4096};
using Values=std::vector<int>;
using Dist=std::vector<double>;
struct Node {
    std::array<int,22> in{};
    int lower=0, equal=0, higher=0;
};
using Graph=std::vector<Node>;

Graph prepare(const Values& fitness) {
    Graph graph(size);
    for(int u=0;u<size;++u) {
        auto& e=graph[u];
        for(int p=1;p<size;p*=3) for(int delta:{-1,1}) {
            if(std::abs((u/p)%3-1+delta)>1) continue;
            const int v=u+p*delta;
            if(fitness[v]<fitness[u]) e.in.at(e.lower++)=v;
            else if(fitness[v]==fitness[u]) e.in.at(21-e.equal++)=v;
            else ++e.higher;
        }
    }
    return graph;
}

void study(int index,const Graph& graph,const Values& net,const Values& cost,
           const Values& fitness,double accept,bool uniform) {
    const int best=*std::max_element(fitness.begin(),fitness.end());
    const int raw=*std::max_element(net.begin(),net.end());
    Dist p(size,uniform?1.0/size:0.0), next(size);
    if(!uniform) p[zero]=1.;
    const bool fixed=!uniform && !graph[zero].higher && (accept==0 || graph[zero].equal==0);
    for(int k=0;k<=times.back();++k) {
        if(std::binary_search(times.begin(),times.end(),k)) {
            long double mass=0, winner=0, gain=0, energy=0, active=0, optimal=0;
            for(int i=0;i<size;++i) {
                mass+=p[i];
                winner+=(fitness[i]==best)*p[i];
                optimal+=(net[i]==raw)*p[i];
                gain+=(net[i]>0)*p[i];
                energy+=p[i]*net[i];
                active+=p[i]*cost[i];
            }
            if(std::abs(mass-1)>1.e-10L) throw std::runtime_error("lost mass");
            std::cout<<index<<' '<<k<<' '<<winner<<' '<<optimal<<' '<<gain<<' '<<energy<<' '<<active<<std::endl;
        }
        if(fixed || k==times.back()) continue;
        for(int u=0;u<size;++u) {
            const auto& e=graph[u];
            double incoming=0, neutral=0;
            for(int j=0;j<e.lower;++j) incoming+=p[e.in[j]];
            for(int j=22-e.equal;j<22;++j) neutral+=p[e.in[j]];
            const double stay=22-e.higher-accept*e.equal;
            next[u]=(p[u]*stay+incoming+accept*neutral)/22;
        }
        p.swap(next);
    }
}

int main() {
    int turns;
    if(!(std::cin>>turns) || turns<=0) return 1;
    Values net(size),cost(size),priced(size);
    for(int u=0;u<size;++u) {
        if(!(std::cin>>net[u]>>cost[u]) || cost[u]<0 || cost[u]>11) return 2;
        priced[u]=32*net[u]-cost[u]*turns;
    }
    std::cout<<std::setprecision(16);
    const auto graph=prepare(net);
    study(0,graph,net,cost,net,0,false);
    study(1,graph,net,cost,net,0.125,false);
    study(2,graph,net,cost,net,1,false);
    study(3,graph,net,cost,net,1,true);
    study(4,prepare(priced),net,cost,priced,1,false);
}
