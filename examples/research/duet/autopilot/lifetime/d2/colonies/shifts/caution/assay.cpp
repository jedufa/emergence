// Detached physical replay. The controller reads the cue and earned rise only.
#include <array>
#include <cassert>
#include <iostream>
#include <string>

enum Rule { Switch, Pending, Parity, Hold, Flip, ResetMinus, ResetPlus, Coin, Take };
struct Cell {
    Rule rule;
    int preference;
    bool reverse, bit;

    bool eat(int cue) const { return cue && (cue==preference || rule==Take); }

    void update(int cue, bool rise, bool coin) {
        if (!cue) {
            if (rule==ResetMinus) preference=-1;
            if (rule==ResetPlus) preference=1;
            if (rule==Flip || (rule==Coin && coin) || (rule<=Parity && reverse))
                preference=-preference;
            // Switch ignores the bit. It can be stored and charged as a sham.
            bit=rule==Parity ? !bit : true;
        } else if (eat(cue)) {
            if (!rise) {
                preference=-preference;
                if (rule==Switch || (rule<=Parity && bit)) reverse=!reverse;
            }
            bit=false;
        }
    }
};

// Chars a,b,c,d encode the two signed cues crossed with whether they pay.
// Chars e,f denote blanks and the independent bit for the coin rival only.
struct Event {
    int cue;
    bool pays, coin;
    explicit Event(char c) : cue(c<'c' ? -1 : (c<'e' ? 1:0)),
            pays(c=='b'||c=='d'), coin(c=='f') { assert('a'<=c && c<='f'); }
    int payment(bool gather, int price) const {
        return 8*(-1-gather+(gather ? (pays ? 8:-8) : 0))-price;
    }
};

struct Effect {
    int eligible=0, first=0, no_gap=0, died=0, plus7=0, plus9=0, minus7=0, minus9=0;
    void print() const {
        std::cout<<' '<<eligible<<' '<<first<<' '<<no_gap<<' '<<died
                 <<' '<<plus7<<' '<<plus9<<' '<<minus7<<' '<<minus9;
    }
};

// Only on the free pending path. The alternative inverts the decision to
// revise the hypothesis after a loss. Compare the first subsequent return.
void intervene(const std::string& path, size_t next, int energy, Cell cell, Effect& count) {
    ++count.first;
    Cell alternate=cell;
    alternate.reverse=!alternate.reverse;
    assert(!cell.bit && cell.rule==Pending);
    // No scheduled return versus death before a scheduled return.
    if (path.find_first_of("ef",next)==std::string::npos) {
        ++count.no_gap;
        return;
    }
    bool resume=false;
    for (size_t j=next;j<path.size();++j) {
        Event e(path[j]);
        const int net=e.payment(cell.eat(e.cue),0);
        const int other=e.payment(alternate.eat(e.cue),0);
        if (resume) {
            assert(e.cue && net!=other);
            switch (net-other) {
                case 56: ++count.plus7; return;
                case 72: ++count.plus9; return;
                case -56: ++count.minus7; return;
                case -72: ++count.minus9; return;
                default: assert(false);
            }
        }
        assert(net==other && alternate.reverse!=cell.reverse);
        energy+=net;
        if (energy<=0) {
            ++count.died;
            return;
        }
        cell.update(e.cue,net>0,false);
        alternate.update(e.cue,other>0,false);
        resume=!e.cue;
    }
    assert(false);
}

struct Total {
    int survived=0, ticks=0, seen=0, right=0, returns=0, hit=0, meals=0, losses=0;
    int changes=0, net8=0;
    void print() const {
        std::cout<<' '<<survived<<' '<<ticks<<' '<<seen<<' '<<right<<' '<<returns<<' '
                 <<hit<<' '<<meals<<' '<<losses<<' '<<changes<<' '<<net8;
    }
};

using Audit=std::array<Effect,4>;
void simulate(const std::string& path, Cell cell, int price, Total& t, Audit* audit) {
    int energy=512, gaps=0;
    bool resume=false, fed=false;
    std::array<bool,4> found{};
    for (size_t j=0;j<path.size();++j) {
        Event e(path[j]);
        const bool eat=cell.eat(e.cue);
        const int net=e.payment(eat,price);
        const bool correct=e.cue && (eat==e.pays);
        t.ticks++;
        t.seen+=e.cue!=0;
        t.right+=correct;
        t.returns+=resume;
        t.hit+=resume && correct;
        t.meals+=eat;
        t.losses+=eat && net<0;
        energy+=net;
        if (energy<=0) break;

        const bool old=cell.reverse;
        cell.update(e.cue,net>0,cell.rule==Coin && e.coin);
        t.changes+=old!=cell.reverse;
        if (audit && eat && net<0) {
            const int kind=gaps ? (gaps%2 ? 3:2) : (fed ? 1:0);
            assert((cell.reverse!=old)==(gaps>0));
            ++(*audit)[kind].eligible;
            if (!found[kind]) {
                found[kind]=true;
                intervene(path,j+1,energy,cell,(*audit)[kind]);
            }
        }
        resume=!e.cue;
        if (resume) ++gaps;
        if (eat) {
            gaps=0;
            fed=true;
        }
    }
    t.survived+=energy>0;
    t.net8+=energy-512;
}

// One output row per independent tape. The four worlds never become four
// replicates. Adaptive rows pool all four initial guesses.
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::array<std::string,4> worlds;
    while (std::cin>>worlds[0]) {
        for (int w=1;w<4;++w) if (!(std::cin>>worlds[w])) return 1;
        Audit audit{};
        for (auto rule:{Switch,Pending,Parity,Hold,Flip,ResetMinus,ResetPlus,Coin,Take}) {
            const bool adaptive=rule<=Parity;
            for (int start=0;start<(rule==Take || adaptive ? 1:2);++start)
                for (int bit=0;bit<=(rule==Pending);++bit)
                    for (int price=0;price<=adaptive;++price) {
                        Total t;
                        for (const auto& path:worlds) for (int i=0;i<(adaptive?4:1);++i) {
                            const int guess=adaptive ? i:start;
                            Cell cell{rule,2*(guess%2)-1,bool(guess/2),bool(bit)};
                            auto probe=rule==Pending && !bit && !price ? &audit:nullptr;
                            simulate(path,cell,price,t,probe);
                        }
                        t.print();
                    }
        }
        for (const auto& row:audit) row.print();
        std::cout<<'\n';
    }
    return std::cin.eof()?0:2;
}
