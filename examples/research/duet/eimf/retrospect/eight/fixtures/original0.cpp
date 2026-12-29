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
std::pair<World,int> simulate(int id,int rate,int enabled) {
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
    return {pop,live};
}
// Compiled after the four-state source. A copy of each live table gains four
// duplicate rows. Branching does not pay energy, change food or restart a life.
#include <algorithm>
struct Genome {
    std::array<unsigned char,56> code{};
    Genome()=default;
    explicit Genome(Word g) {
        for(int i=0;i<8;i++) code[i]=(g>>(3*(i%4)))&7;
        for(int i=0;i<48;i++) code[8+i]=(g>>(12+2*(i%24)))&3;
    }
    bool flip(int site) {
        int k=site/3;
        unsigned char dest=code[k]^(1<<(site%3));
        if (k<8 && (dest==2 || dest==5)) return false;
        code[k]=dest;
        return true;
    }
    std::string text() const {
        std::string s;
        for(auto v:code) s+=char('0'+v);
        return s;
    }
};
struct Rich {
    Genome g;
    int sign, rule, state=0, energy=64;
    int gap=0; bool first=false;
};
using Colony=std::array<Rich,N>;
struct Costs {
    long long changes=0, dropped=0, excess=0, high=0, proposed=0;
};
long long stored(const Colony& w) {
    long long total=0;
    for(const Rich& cell:w) if(cell.energy>0) total+=cell.energy;
    return total;
}
void branch(int id,const World& prev,int live,int noise,int enabled) {
    Colony pop;
    int start=live;
    for(int j=0;j<N;++j) {
        const auto& cell=prev[j];
        pop[j]={Genome(cell.g),cell.sign,cell.rule,cell.state,cell.energy,cell.gap};
#ifdef EARLY
        // EARLY applies the old rule when scheduling a blank. Branches
        // expect the pre-blank sign and apply the new rule at its end.
        if (cell.energy>0 && cell.gap && cell.rule) pop[j].sign=-pop[j].sign;
#endif
    }
    auto initial=stored(pop);
    Random food(24817100000ULL+id), space(22009000000ULL+id), mut(33121700000ULL+id);
    Random signs(90023400000ULL+id), modes(38142200000ULL+id), other(16911400000ULL+id);
    Counts a;
    Costs b;
    std::vector<int> free;
    std::vector<Rich> kids;
    free.reserve(N);
    kids.reserve(N);
    Random length(61021200000ULL+id); int tick=0;
    for (int cut:{16384,65536,262144}) {
        for (;tick<cut && live;++tick) {
            free.clear();
            kids.clear();
            for(int j=0;j<N;++j) {
                auto& x=pop[j];
                if(x.energy<=0) {free.push_back(j);continue;}
                ++a.choices;
                b.high+=x.state>=4;
                int cue=0, paid=x.sign;
                if(x.gap) {
                    ++a.gaps;
                    --x.gap;
                    if(!x.gap) {
                        x.first=true;
                        int change=modes(16)==0;
                        a.flips+=change;
                        x.rule^=change;
                        if(x.rule) x.sign=-x.sign;
                    }
                } else {
                    int coin=other(8);
                    bool shock=x.first && coin<noise;
                    x.first=false;
                    b.changes+=shock;
                    if(shock) paid=-paid;
                    cue=2*food(2)-1;
                    if(food(5)==0) {
                        x.gap=1+length(5);
                    }
                }
                const auto& z=x.g.code;
                const int u=x.state;
                const int k=1+cue;
#ifndef SPLIT
                int grab=(z[u]>>k)&1;
                int net=-1-grab+grab*(paid==cue?8:-8);
                int dst=z[8+6*u+2*k+(net>0)]&(enabled?7:3);
#else
                int grab=bool(z[u]&(1<<k));
                int net=grab?(cue==paid?6:-10):-1;
                int dst=z[2*(3*u+cue+1)+8+int(cue==paid && grab)]%(enabled?8:4);
#endif
                a.takes+=grab;
                a.bad+=grab && net<0;
                x.energy+=net;
                if(x.energy<=0) {
                    b.excess-=x.energy;
                    ++a.died;
                    free.push_back(j);
                    continue;
                }
                x.state=dst;
                if(x.energy<128) continue;
                ++a.born;
                x.energy-=64;
                auto g=x.g;
                if(mut(4)==0) {
                    ++b.proposed;
                    a.edits+=g.flip(mut(168));
                }
                kids.push_back({g,2*signs(2)-1,signs(2)});
            }
            for(const auto& child:kids) {
                int slot;
                if(free.empty()) {
                    slot=space(N);
                    b.dropped+=pop[slot].energy;
                    ++a.replaced;
                } else {
                    int i=space(free.size());
                    slot=free[i]; free[i]=free.back(); free.pop_back();
                }
                pop[slot]=child;
            }
            live=N-int(free.size());
        }
        auto finish=stored(pop);
        assert(start+a.born-a.died-a.replaced==live);
        assert(initial+8*(a.takes-2*a.bad)-a.takes-a.choices+b.excess-b.dropped==finish);
        Random rank(10603500000ULL+id+10000000ULL*cut);
        int chosen=live?rank(live):-1;
        std::string select="-";
        std::map<std::string,int> histogram;
        int n=0;
        for(const auto& cell:pop) if(cell.energy>0) {
            if(n==chosen) select=cell.g.text();
            if(cut==262144) ++histogram[cell.g.text()];
            ++n;
        }
        assert(n==live);
        std::cout<<"b "<<id<<' '<<noise<<' '<<enabled<<' '<<cut<<' '<<tick<<' '
                 <<start<<' '<<live<<' '<<initial<<' '<<finish<<' '
                 <<a.born<<' '<<a.died<<' '<<a.replaced<<' '<<a.choices<<' '
                 <<a.gaps<<' '<<a.flips<<' '<<a.takes<<' '<<a.bad<<' '
                 <<b.proposed<<' '<<a.edits<<' '<<b.high<<' '<<b.changes<<' '
                 <<b.dropped<<' '<<b.excess<<' '<<chosen<<' '<<select;
        for(const auto& [g,count]:histogram) std::cout<<' '<<g<<','<<count;
        std::cout<<'\n';
    }
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    for(int id=std::stoi(argv[1]);id<std::stoi(argv[2]);++id) {
        auto [pop,live]=simulate(id,1,1);
        for(int noise:{0,1}) branch(id,pop,live,noise,1);
    }
    return std::cout.flush()?0:1;
}
