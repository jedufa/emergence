// Reference arithmetic on already archived decisions. No world transitions.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
using State = array<int,6>;
using Scores = array<int,7>;
struct Record { int action, energy; Scores base; };
struct Circuit {
    int width=0;
    State receptor{};
    array<State,6> edge{};
    array<Scores,6> effect{};
    static int sign(int x) { return (x>0)-(x<0); }
    Circuit(string a, string b) {
        assert(a.at(0)=='s' && b.at(0)=='s');
        size_t length=max(a.size(),b.size());
        a.resize(length,'3'); b.resize(length,'3');
        auto gene=[&](size_t k){return a.at(k)-'3'+b.at(k)-'3';};
        for (size_t p=1;p<length;) {
            int i=width++;
            assert(i<6);
            receptor[i]=sign(gene(p));
            for(int j=0;j<7;j++) effect[i][j]=96*gene(p+2+j);
            for(int j=0;j<=i;j++) edge[i][j]=sign(gene(p+9+2*j));
            p+=10+2*i;
            assert(p<=length);
        }
    }
    State step(const State& h,int input,const State* diagonal=nullptr) const {
        State v{};
        for (int i=0;i<width;i++) {
            int x=receptor[i]*input;
            for (int j=0;j<i;j++) x+=edge[i][j]*h[j];
            x+=edge[i][i]*(diagonal ? (*diagonal)[i]:h[i]);
            v[i]=clamp(x,-1023,1023);
        }
        return v;
    }
    pair<int,bool> decide(const State& h, Scores scores) const {
        for(int i=0;i<width;i++) for(int j=0;j<7;j++) scores[j]+=sign(h[i])*effect[i][j];
        auto m=max_element(scores.begin(),scores.end());
        return {int(m-scores.begin()),count(scores.begin(),scores.end(),*m)==1};
    }
};

int main() {
    int uid, n;
    string a,b;
    while(cin>>uid>>n>>a>>b) {
        assert(n>=0 && n<=511);
        Circuit net(a,b);
        vector<State> h(n+1);
        vector<Record> r(n);
        vector<bool> certain(n);
        for(int t=0;t<n;t++) {
            auto& item=r[t];
            cin>>item.action>>item.energy;
            for(int& v:item.base) cin>>v;
            auto [action,unique]=net.decide(h[t],item.base);
            assert(cin && item.energy>0 && action==item.action);
            certain[t]=unique;
            h[t+1]=net.step(h[t],item.energy);
        }
        for(int i=0;i+1<n;i++) {
            const int z=r[i].energy;
            int alternatives[]={r[i+1].energy,z+1,max(z-1,1),z};
            for(int arm=0;arm<4;arm++) {
                if(arm==0 && i+2>=n) continue;
                int v=alternatives[arm];
                State s=net.step(h[i],v);
                int gap=-1, winner=-1, strict=0, earlier=-1, joined=-1;
                // -1 ends by state coalescence. -2 reaches the record boundary.
                if(v==z) gap=-3;
                else for(int t=i+1;t<n;t++) {
                    if(s==h[t]) {gap=-1;break;}
                    auto [action,unique]=net.decide(s,r[t].base);
                    if(action!=r[t].action) {
                        gap=t-i-1;
                        strict=unique && certain[t];
                        winner=action;
                        break;
                    }
                    gap=-2;
                    s=net.step(s,r[t].energy);
                }
                if(arm==3) assert(s==h[i+1] && gap==-3);
                if(gap>=6 && strict) {
                    State c=net.step(h[i],v);
                    for(int t=i+1;t<=i+1+gap;t++) {
                        if(joined<0 && c==h[t]) joined=t-i-1;
                        if(earlier<0 && net.decide(c,r[t].base).first!=r[t].action)
                            earlier=t-i-1;
                        if(t==i+1+gap) {assert(c==h[t]);break;}
                        c=net.step(c,r[t].energy,&h[t]);
                    }
                    assert(joined>=0 && joined<=6);
                }
                cout<<uid<<' '<<i+1<<' '<<arm<<' '<<gap<<' '<<winner<<' '
                    <<strict<<' '<<earlier<<' '<<joined<<'\n';
            }
        }
    }
    assert(cin.eof());
}
