// Duplicate the two rows of the earlier ecology. The diagnostic is offline.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using Rng = std::mt19937_64;
using Word = std::uint64_t;
constexpr int N=256, legal[]={0,1,3,7,6,4};
int pick(Rng& r,int n) {
    Word floor=(Word(0)-Word(n))%n, x;
    do x=r(); while (x<floor);
    return x%n;
}
Word duplicate(int a,int b,int code) {
    Word result=(a+8*b)*65;
    for (int j=0;j<24;++j)
        result|=Word((code>>(j%12))&1)<<(12+2*j);
    return result;
}
bool valid(Word g) {
    for (int j:{0,3,6,9}) {
        int row=(g>>j)&7;
        if (row==2 || row==5) return false;
    }
    return true;
}
struct Cell {
    Word g;
    int sign, energy=36, state=0, gap=0, seen=0;
};
void run(int id,int enabled) {
    Rng init(98255150000ULL+id), food(41891380000ULL+id), space(55172900000ULL+id);
    Rng changes(59571130000ULL+id), signs(81385000000ULL+id);
    std::array<Cell,N> cells;
    for (auto& x:cells) {
        int a=legal[pick(init,6)];
        int b=legal[pick(init,6)];
        x={duplicate(a,b,pick(init,4096)),2*pick(signs,2)-1};
    }
    std::vector<int> free;
    std::vector<Cell> kids;
    int live=N, tick=0, births=0, deaths=0, displaced=0, decisions=0, extra=0;
    for (int cut:{4096,16384,65536}) {
        for (;tick<cut && live;++tick) {
            free.clear();
            kids.clear();
            for (int i=0;i<N;++i) {
                auto& x=cells[i];
                if (x.energy<=0) {free.push_back(i);continue;}
                ++decisions;
                extra+=(x.state>=2);
                int cue=0;
                if (x.gap) {
                    --x.gap;
                    if (!x.gap) x.sign=-x.sign;
                } else {
                    if (x.seen && pick(food,32)==0) x.sign=-x.sign;
                    x.seen=1;
                    cue=2*pick(food,2)-1;
                    if (pick(food,6)==0) x.gap=2+2*pick(food,2);
                }
                int index=3*x.state+1+cue;
                int eat=(x.g>>index)&1;
                int delta=-1-eat+eat*(cue==x.sign?8:-8);
                x.energy+=delta;
                if (x.energy<=0) {free.push_back(i); ++deaths; continue;}
                int offset=12+4*index+2*(delta>0);
                x.state=(x.g>>offset)&(enabled?3:1);
                if (x.energy<72) continue;
                x.energy-=36;
                ++births;
                Word g=x.g;
                if (pick(changes,4)==0) {
                    Word candidate=g^(Word(1)<<pick(changes,60));
                    if (valid(candidate)) g=candidate;
                }
                kids.push_back({g,2*pick(signs,2)-1});
            }
            for (const auto& y:kids) {
                int k;
                if (free.empty()) {k=pick(space,N);++displaced;}
                else {
                    int i=pick(space,int(free.size()));
                    k=free[i]; free[i]=free.back(); free.pop_back();
                }
                cells[k]=y;
            }
            live=N-int(free.size());
            assert(live==N+births-deaths-displaced);
        }
        Rng draw(93991300000ULL+id+10000000ULL*cut);
        int rank=live?pick(draw,live):-1;
        std::cout<<id<<' '<<enabled<<' '<<cut<<' '<<tick<<' '<<births<<' '<<deaths<<' '
                 <<displaced<<' '<<decisions<<' '<<extra<<' '<<live<<' '<<rank;
        for (auto& x:cells) if (x.energy>0) std::cout<<' '<<x.g;
        std::cout<<'\n';
    }
}
int main(int argc,char** argv) {
    if (argc!=3) return 1;
    for (int i=std::stoi(argv[1]);i<std::stoi(argv[2]);++i)
        for (int b:{0,1}) run(i,b);
}
