// Small closed digital populations. Only energy and available space govern births.
// No call to the diagnostic predicate affects a decision, parent or sampling draw.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using Rand=std::mt19937_64;
constexpr int N=256, horizon=4096;
constexpr int legal[]={0,1,3,7,6,4};
int pick(Rand& r, int n) {
    // Drop a short prefix so every residue has the same number of representatives.
    uint64_t limit=(uint64_t(0)-uint64_t(n))%n, x;
    do x=r(); while (x<limit);
    return x%n;
}
int act(int g,int s,int cue) { return (g>>(3*s+1+cue))&1; }
int next(int g,int s,int cue,int gain) { return (g>>(6+2*(3*s+1+cue)+gain))&1; }
bool passes(int g) {
    for (int good:{-1,1}) for (int start:{-1,1}) {
        int s=0;
        for (int cue:{start,-start}) s=next(g,s,cue,cue==good);
        for (int k=1;k<=5;++k) {
            s=next(g,s,0,0);
            if (k==2 || k==5)
                for (int q:{-1,1}) if (act(g,s,q)!=(q==good)) return false;
        }
    }
    return true;
}
bool valid(int g) {
    for (int i:{0,3}) if (((g>>i)&7)==2 || ((g>>i)&7)==5) return false;
    return true;
}
struct Cell {
    int g, founder, sign;
    int energy=36, s=0, gap=0, seen=0, gen=0, edits=0;
    int first=-1, prior=-1, acquired=-1, reversions=0;
};
Cell newborn(int g,int founder,int sign) {
    Cell x{g,founder,sign};
    if (passes(g)) x.first=0;
    return x;
}
void run(int id,int gap,int mutate) {
    Rand init(98255150000ULL+id), food(41891380000ULL+id), space(55172900000ULL+id);
    Rand changes(59571130000ULL+id), signs(81385000000ULL+id), draw(93991300000ULL+id);
    std::array<Cell,N> cells;
    int initial=0, first_slot=-1;
    for (int i=0;i<N;++i) {
        int a=legal[pick(init,6)];
        int b=legal[pick(init,6)];
        int g=a+(b<<3)+(pick(init,4096)<<6);
        cells[i]=newborn(g,g,2*pick(signs,2)-1);
        initial+=passes(g);
    }
    int deaths=0, births=0, displaced=0, proposed=0, edits=0, novel=0;
    int live=N, tick=0, alarms=0, offers=0, blanks=0;
    std::vector<int> free;
    std::vector<Cell> kids;
    for (;tick<horizon && live;++tick) {
        free.clear();
        kids.clear();
        for (int i=0;i<N;++i) {
            auto& x=cells[i];
            if (x.energy<=0) {free.push_back(i);continue;}
            int cue=0;
            if (x.gap) { --x.gap; ++blanks; }
            else {
                ++offers;
                if (x.seen && pick(food,32)==0) x.sign=-x.sign;
                x.seen=1;
                cue=2*pick(food,2)-1;
                if (gap && pick(food,6)==0) x.gap=2+pick(food,4);
            }
            int gather=act(x.g,x.s,cue);
            int balance=-1-gather+gather*(x.sign==cue?8:-8);
            x.energy+=balance;
            if (x.energy<=0) { ++deaths; free.push_back(i); continue; }
            x.s=next(x.g,x.s,cue,balance>0);
            if (x.energy<72) continue;
            x.energy-=36;
            ++births;
            int g=x.g;
            if (mutate && pick(changes,4)==0) {
                ++proposed;
                int candidate=g^(1<<pick(changes,18));
                if (valid(candidate)) {g=candidate; ++edits;}
            }
            Cell y=newborn(g,x.founder,2*pick(signs,2)-1);
            y.gen=x.gen+1; y.edits=x.edits+(g!=x.g);
            y.first=x.first; y.prior=x.prior; y.acquired=x.acquired;
            y.reversions=x.reversions+(passes(x.g) && !passes(g));
            if (passes(g) && !passes(x.g)) {
                ++novel;
                if (y.first<0) {y.first=y.gen; y.prior=x.g; y.acquired=g;}
            }
            kids.push_back(y);
        }
        for (const auto& y:kids) {
            int k;
            if (free.empty()) {k=pick(space,N); ++displaced;}
            else {
                int i=pick(space,int(free.size()));
                k=free[i]; free[i]=free.back(); free.pop_back();
            }
            cells[k]=y;
        }
        live=N-int(free.size());
        assert(live==N+births-deaths-displaced);
        if (first_slot<0 && novel) first_slot=tick+1;
    }
    std::vector<int> occupied;
    for (int i=0;i<N;++i) if (cells[i].energy>0) {
        occupied.push_back(i); alarms+=passes(cells[i].g);
    }
    assert(live==int(occupied.size()));
    std::cout<<id<<','<<gap<<','<<mutate<<','<<initial<<','<<tick<<','<<live<<','<<births<<','
        <<deaths<<','<<displaced<<','<<proposed<<','<<edits<<','<<novel<<','<<first_slot<<','
        <<offers<<','<<blanks<<','<<alarms;
    if (live) {
        const auto& x=cells[occupied[pick(draw,live)]];
        std::cout<<','<<x.g<<','<<x.founder<<','<<x.gen<<','<<x.edits<<','<<x.first
                 <<','<<x.prior<<','<<x.acquired<<','<<x.reversions;
    } else std::cout<<",-1,-1,-1,-1,-1,-1,-1,-1";
    std::cout<<'\n';
}
int main() {
    std::cout<<"id,gap,mutate,initial,ticks,live,births,deaths,displaced,proposals,accepted,crossings,first_tick,offers,blanks,carriers,draw,founder,generation,edits,first_generation,prior,acquired,reversions\n";
    for (int id=0;id<128;++id)
        for (int gap:{0,1}) for (int mutation:{0,1}) run(id,gap,mutation);
}
