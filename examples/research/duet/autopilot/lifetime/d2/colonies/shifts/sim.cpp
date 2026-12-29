// Small, nonspatial food ecology. No diagnostic behavior enters the birth process.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

using Word=std::uint64_t;
struct Random {
    std::mt19937_64 core;
    explicit Random(Word seed): core(seed) {}
    int operator()(unsigned n) {
        const Word lo=(Word(0)-n)%n;
        Word z;
        do z=core(); while(z<lo);
        return int(z%n);
    }
};
constexpr int N=256;
constexpr int legal[]={0,1,3,7,6,4};
Word duplicate(int a,int b,int code) {
    Word g=(a+8*b)*65;
    for (int j=0;j<24;++j) g|=Word((code>>(j%12))&1)<<(12+2*j);
    return g;
}
bool valid(Word g) {
    for (int j=0;j<12;j+=3) {
        int row=(g>>j)&7;
        if (row==2 || row==5) return false;
    }
    return true;
}
struct Cell {
    Word g;
    int sign, rule, state=0, energy=64;
    bool gap=false;
};
struct Counts {
    long long born=0, died=0, replaced=0, choices=0, gaps=0, flips=0,
              edits=0, upper=0, bad=0, takes=0;
};
using World=std::array<Cell,N>;
void snapshot(int id,int rate,int enabled,int cut,int tick,int live,const Counts& a,
              const World& pop) {
    Random draw(93991300000ULL+id+10000000ULL*cut);
    int index=live?draw(live):-1;
    Word chosen=0;
    std::map<Word,int> hist;
    int j=0;
    for (const Cell& x:pop) if (x.energy>0) {
        ++hist[x.g];
        if (j==index) chosen=x.g;
        ++j;
    }
    assert(j==live && live==N+a.born-a.died-a.replaced);
    std::cout<<id<<' '<<rate<<' '<<enabled<<' '<<cut<<' '<<tick<<' '<<live
             <<' '<<a.born<<' '<<a.died<<' '<<a.replaced<<' '<<a.choices<<' '
             <<a.gaps<<' '<<a.flips<<' '<<a.edits<<' '<<a.upper<<' '<<a.bad<<' '
             <<a.takes<<' '<<index<<' '<<std::hex<<chosen<<std::dec;
    for (auto [g,count]:hist) std::cout<<' '<<std::hex<<g<<std::dec<<','<<count;
    std::cout<<'\n';
}
void simulate(int id,int rate,int enabled) {
    Random init(98255150000ULL+id), food(41891380000ULL+id), space(55172900000ULL+id);
    Random mutate(59571130000ULL+id), signs(81385000000ULL+id), regimes(74199000000ULL+id);
    World pop;
    for (Cell& x:pop) {
        int a=legal[init(6)];
        int b=legal[init(6)];
        x={duplicate(a,b,init(4096)),2*signs(2)-1,signs(2)};
    }
    Counts tally;
    std::vector<int> free;
    std::vector<Cell> kids;
    int tick=0,live=N;
    for (int cut:{4096,16384,65536}) {
        for (;tick<cut && live;++tick) {
            free.clear();
            kids.clear();
            for (int j=0;j<N;++j) {
                Cell& x=pop[j];
                if (x.energy<=0) {free.push_back(j);continue;}
                ++tally.choices;
                tally.upper+=x.state>=2;
                int cue=0, change=0;
                if (x.gap) {
                    x.gap=false;
                    ++tally.gaps;
                    change=regimes(16)<rate;
                    tally.flips+=change;
                    x.rule^=change;
#ifndef EARLY
                    if (x.rule) x.sign=-x.sign;
#endif
                } else {
                    cue=2*food(2)-1;
                    x.gap=food(5)==0;
                }
                int bit=3*x.state+1+cue;
                int gather=(x.g>>bit)&1;
                int net=-1-gather+gather*(x.sign==cue?8:-8);
                tally.takes+=gather;
                tally.bad+=gather && net<0;
                x.energy+=net;
#ifdef EARLY
                // The blank cannot be good under either sign.
                if (cue && x.gap && x.rule) x.sign=-x.sign;
                if (!cue && change) x.sign=-x.sign;
#endif
                if (x.energy<=0) {++tally.died;free.push_back(j);continue;}
                x.state=(x.g>>(12+4*bit+2*(net>0)))&(enabled?3:1);
                if (x.energy<128) continue;
                x.energy-=64;
                ++tally.born;
                Word g=x.g;
                if (mutate(4)==0) {
                    Word candidate=g^(Word(1)<<mutate(60));
                    if (valid(candidate)) {g=candidate;++tally.edits;}
                }
                kids.push_back({g,2*signs(2)-1,signs(2)});
            }
            for (Cell& kid:kids) {
                int slot;
                if (free.empty()) {slot=space(N);++tally.replaced;}
                else {
                    int i=space(free.size());
                    slot=free[i]; free[i]=free.back(); free.pop_back();
                }
                pop[slot]=kid;
            }
            live=N-int(free.size());
        }
        snapshot(id,rate,enabled,cut,tick,live,tally,pop);
    }
}
int main(int argc,char** argv) {
    if (argc!=3) return 1;
    const int first=std::stoi(argv[1]),last=std::stoi(argv[2]);
    for (int id=first;id<last;++id)
        for (int q:{0,1,8}) for (int enabled:{0,1}) simulate(id,q,enabled);
    return std::cout.flush()?0:1;
}
