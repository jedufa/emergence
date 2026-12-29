// Evaluate one fixed controller per record. Selection and reproductive actions are absent.
#include <array>
#include <cassert>
#include <iostream>
#include <vector>
#include <string>

struct Step { int cue, good, other, guess, gap; };
struct Row { int eat, next[2]; };
struct Stimulus { int cue, rise; };
using Table = std::array<std::array<Row,3>,32>;
using Tape = std::vector<Step>;
struct Score {
    int survived=0, net=0, alive=0, seen=0, right=0, costs=0;
    int returns[3]={}, late[3]={}, correct[3]={}, losses=0;
    void print() const {
        std::cout<<' '<<survived<<' '<<net<<' '<<alive<<' '<<seen<<' '<<right<<' '<<costs;
        for (auto k:returns) std::cout<<' '<<k;
        for (auto k:late) std::cout<<' '<<k;
        for (auto k:correct) std::cout<<' '<<k;
        std::cout<<' '<<losses;
    }
};
enum {Full, Recent, Clear, False, Sham};
void score(const Table& m,const Tape& tape,Score& result,int treatment,int lottery) {
    int s=0, energy=64;
    Stimulus past[2]={};
    int used=0;
    for (const Step& x:tape) {
        ++result.alive;
        if(treatment==Recent) {
            s=0;
            for(int j=0;j<used;++j) s=m[s][past[j].cue+1].next[past[j].rise];
        }
        const auto& row=m[s][x.cue+1];
        const int gather=row.eat;
        int net=-1-gather+gather*(x.good?8:-8);
        energy+=net;
        result.costs+=1+gather;
        result.losses+=gather && net<0;
        if(x.cue) {
            ++result.seen;
            result.right+=gather==x.good;
            if(x.gap>=0) {
                int phase=x.gap/16;
                ++result.returns[phase];
                result.correct[phase]+=gather==x.good;
                result.late[phase]+=((x.gap%16)>=8)&&(gather==x.good);
            }
        }
        if(energy<=0) break;
        const int rise=treatment==False?gather*x.other:int(net>0);
        if(treatment==Recent) {
            if(used==2) past[0]=past[1];
            past[used==0?0:1]={x.cue,rise};
            if(used<2) ++used;
        }
        s=row.next[rise];
        if(!x.cue) {
            if(lottery) s^=x.guess;
            if(treatment==Clear) s=0;
            if(treatment==Sham) {
                int stored=s;
                s=0;
                s=stored;
            }
        }
    }
    result.survived+=energy>0;
    result.net+=energy-64;
}
int main() {
    int n;
    if(!(std::cin>>n) || n!=64) return 1;
    std::vector<Tape> tapes(n);
    for(auto& tape:tapes) {
        int count;
        std::cin>>count;
        if(count<1 || count>10000) return 2;
        for(int i=0;i<count;++i) {
            Step x;
            if(!(std::cin>>x.cue>>x.good>>x.other>>x.guess>>x.gap)) return 3;
            assert(x.cue>=-1 && x.cue<=1 && (x.good>>1)==0 && (x.other>>1)==0);
            assert(x.cue || (!x.good && !x.other));
            assert(x.guess==0 || x.guess==1);
            assert(x.gap>=-1 && x.gap<48);
            tape.push_back(x);
        }
    }
    std::string name;
    int size,howmany,lottery;
    while(std::cin>>name>>size>>howmany>>lottery) {
        assert(size>=1 && size<=32 && (howmany==5 || howmany==1));
        Table m{};
        for(int i=0;i<size;++i) for(auto& r:m[i]) {
            if(!(std::cin>>r.eat>>r.next[0]>>r.next[1])) return 4;
            assert(r.eat==0 || r.eat==1);
            for(auto k:r.next) assert(k>=0 && k<size);
        }
        std::cout<<name;
        for(int treatment=0;treatment<howmany;++treatment) {
            Score tally;
            for(const auto& tape:tapes) score(m,tape,tally,treatment,lottery);
            tally.print();
        }
        std::cout<<'\n';
    }
    return std::cout.flush() && std::cin.eof()?0:5;
}
