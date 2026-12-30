// Product of an 8-row candidate with each reference's minimal post-birth machine.
// A row must map to a single reference state because all reference states
// are distinguishable. Birth is separate since it has no leading blank.
struct Label {int mask,guess,root[4],actions[8],next[8][5];};
#include "rules.hpp"
inline int classify(const Genome &w){
    auto &g=w.code;
    int first=g[0]&5;
    if(first!=1&&first!=4)return -1;
    int count_a=0,count_b=0;
    for(int j=0;j<8;++j){count_a+=g[j]==1;count_b+=g[j]==4;}
    if(count_a<minA||count_b<minB)return -1;
    int l=g[8],r=g[12];
    if((g[l]!=1&&g[l]!=4)||(g[r]!=1&&g[r]!=4))return -1;
    for(int i=first==1?0:1;i<68;i+=2){
        const auto& t=tasks[i];
        int map[8]={-1,-1,-1,-1,-1,-1,-1,-1},stack[8],top=0;
        auto pair=[&](int a,int b){
            if(map[a]!=-1)return map[a]==b;
            if(g[a]!=t.actions[b])return false;
            map[a]=b;stack[top++]=a;return true;
        };
        bool ok=pair(l,t.root[0])&&pair(r,t.root[2])&&
            pair(g[8+(first==1?1:5)],t.root[first==1?1:3]);
        while(top&&ok){
            int a=stack[--top];auto& row=t.next[map[a]];
            auto p=&g[8+6*a];
            ok=pair(p[2],row[4])&&pair(p[0],row[0])&&pair(p[4],row[2])&&
                (g[a]==1?pair(p[1],row[1]):pair(p[5],row[3]));
        }
        if(ok)return i;
    }
    return -1;
}
struct Track{int id=0,label=-1,gain=0;};
struct Gain{int serial,mother,tick,label;std::string code,parent;
    int ending=0,reason=0,children=0,seen=0,trigger=0,actual=0,first_loss=0,occupancy=0,peak=0,copies=0;
};
struct Observer{
    Track slots[N]{},pending[N]{};
    int used=0,n=0;
    std::vector<Gain> gains{{}};
    void init(int i,const Rich& x){
        if(x.energy>0)assert(classify(x.g)<0);
        slots[i].id=i+1;
    }
    void leave(int i,int t,int reason){
        auto x=slots[i];
        if(x.gain){
            auto& g=gains[x.gain];--g.occupancy;
            if(g.serial==x.id){g.ending=t;g.reason=reason;}
        }
        slots[i]={};
    }
    void expose(int i,const Rich& x,int cue,int net,bool first,int t){
        auto a=slots[i];auto& g=gains[a.gain];
        if(a.id==g.serial)++g.seen;
        if(!first||cue!=1||net!=-10)return;
        // Exact immediate diagnostic for a protected return. Counterfactually
        // change bad to good feedback and inspect behavior on a repeated B.
        auto& z=x.g.code;
        int loss=z[8+6*x.state+4],gain=z[8+6*x.state+5];
        bool both=(z[loss]&4)&&(z[gain]&4);
        if(!both)return;
        ++g.trigger;g.actual+=a.id==g.serial;
        if(!g.first_loss)g.first_loss=t;
    }
    void add(int i,const Genome& g,const Genome& orig,int tick,bool edited){
        auto m=slots[i];
        int lab=edited?classify(g):m.label,ix=0;
        if(m.gain&&m.id==gains[m.gain].serial)++gains[m.gain].children;
        if(lab>=0){
            if(m.label>=0 && tasks[m.label].mask==tasks[lab].mask)ix=m.gain;
            else{
                ix=gains.size();gains.push_back({N+n+1,m.id,tick,lab,g.text(),orig.text()});
            }
            ++gains[ix].copies;
        }
        pending[used++]={N+(++n),lab,ix};
    }
    void place(int slot,int k,int tick){
        leave(slot,tick,2);auto a=slots[slot]=pending[k];
        if(a.gain){auto& g=gains[a.gain];++g.occupancy;g.peak=std::max(g.peak,g.occupancy);}
    }
    void report(int id,int noise,int chosen,const Colony& pop){
        for(int k=1;k<int(gains.size());++k){
            const auto& x=gains[k];const auto& t=tasks[x.label];
            std::cout<<"G "<<id<<' '<<noise<<' '<<k<<' '<<x.serial<<' '<<x.mother<<' '<<x.tick<<' '<<t.mask<<' '<<t.guess<<' '<<x.code<<' '<<x.parent<<' '<<x.ending<<' '<<x.reason<<' '<<x.children<<' '<<x.seen<<' '<<x.trigger<<' '<<x.actual<<' '<<x.first_loss<<' '<<x.occupancy<<' '<<x.peak<<' '<<x.copies<<'\n';
        }
        int rank=0;
        for(int i=0;i<N;++i)if(pop[i].energy>0){
            auto& a=slots[i];assert(a.label==classify(pop[i].g));
            if(a.gain){
                auto& t=tasks[a.label];
                std::cout<<"H "<<id<<' '<<noise<<' '<<a.gain<<' '<<a.id<<' '<<t.mask<<' '<<t.guess<<' '<<pop[i].g.text()<<' '<<(rank==chosen)<<'\n';
            }
            ++rank;
        }
    }
};
