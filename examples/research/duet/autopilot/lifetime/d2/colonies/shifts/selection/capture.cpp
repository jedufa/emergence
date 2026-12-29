// Reconstruct the unmodified slow-change arm. No counterfactual is run here.
#include "source.hpp"
#include <algorithm>

struct Life {
    int born=0, end=0, removal=0, count=0, prior=0;
    // end: zero while still alive. removal: 1 energy death, 2 displacement.
};
struct Birth { Cell cell; int id; };

void capture(int id) {
    Random init(98255150000ULL+id), food(41891380000ULL+id), space(55172900000ULL+id);
    Random mutate(59571130000ULL+id), signs(81385000000ULL+id), regimes(74199000000ULL+id);
    World pop{}, anchor{};
    std::array<int,N> resident{};
    std::vector<Life> lives(N+1);
    lives.reserve(300000);
    for (int j=0; j<N; ++j) {
        int a=legal[init(6)];
        int b=legal[init(6)];
        pop[j]={duplicate(a,b,init(4096)),2*signs(2)-1,signs(2)};
        resident[j] = j+1;
        assert(!exact(pop[j].g));
    }
    int focal=0, parent=0, previous=0, slot=-1, sign=0, rule=0;
    Word original=0, edited=0;
    Counts tally;
    std::vector<int> free;
    std::vector<Birth> queue;
    int tick=0, live=N;
    for (int cut : {4096,16384,65536}) {
        while (tick<cut && live) {
            ++tick;
            free.clear();
            queue.clear();
            for (int j=0; j<N; ++j) {
                Cell& x=pop[j];
                if (x.energy<=0) {free.push_back(j);continue;}
                ++tally.choices;
                tally.upper+=x.state>=2;
                int cue=0;
                if (x.gap) {
                    x.gap=false;
                    ++tally.gaps;
                    int change=regimes(16)<1;
                    tally.flips+=change;
                    x.rule^=change;
                    if (x.rule) x.sign=-x.sign;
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
                if (x.energy<=0) {
                    ++tally.died;
                    free.push_back(j);
                    Life& dead = lives[resident[j]];
                    dead.end=tick;
                    dead.removal=1;
                    resident[j]=0;
                    continue;
                }
                x.state=transition(x.g,bit,net>0);
                if (x.energy<128) continue;
                x.energy-=64;
                ++tally.born;
                Word g=x.g;
                if (mutate(4)==0) {
                    Word candidate=g^(Word(1)<<mutate(60));
                    if (valid(candidate)) {g=candidate;++tally.edits;}
                }
                int child=int(lives.size());
                Cell baby{g,2*signs(2)-1,signs(2)};
                queue.push_back({baby,child});
                Life& mom=lives[resident[j]];
                mom.count+=tick-mom.born<=horizon;
                if (g==x.g) {
                    mom.prior=child;
                } else if (!focal && exact(g)) {
                    assert(!exact(x.g));
                    focal=child;
                    parent=resident[j];
                    previous=mom.prior;
                    original=x.g;
                    edited=g;
                    sign=baby.sign;
                    rule=baby.rule;
                }
                lives.push_back({tick});
            }
            for (const auto& baby : queue) {
                int dest;
                if (free.empty()) {
                    dest=space(N);
                    ++tally.replaced;
                    Life& lost=lives[resident[dest]];
                    lost.end=tick;
                    lost.removal=2;
                } else {
                    int i=space(free.size());
                    dest=free[i];
                    free[i]=free.back();
                    free.pop_back();
                }
                resident[dest]=baby.id;
                pop[dest]=baby.cell;
            }
            live=N-int(free.size());
            if (focal && tick==lives[focal].born) {
                auto p=std::find(resident.begin(),resident.end(),focal);
                if (p!=resident.end()) {
                    slot=int(p-resident.begin());
                    anchor=pop;
                } else {
                    assert(lives[focal].end==tick && lives[focal].removal==2);
                }
            }
        }
        snapshot(id,1,1,cut,tick,live,tally,pop);
    }
    std::cout << id << ' ' << focal << ' ' << parent << ' ' << previous << ' '
              << slot << ' ' << sign << ' ' << rule << ' ' << original << ' ' << edited;
    for (int n : {focal,previous}) {
        const auto& x=lives[n];
        std::cout << ' ' << x.born << ' ' << x.end << ' ' << x.removal << ' ' << x.count;
    }
    std::cout << '\n';
    if (slot>=0) for (const auto& x : anchor)
        std::cout << x.g << ' ' << x.sign << ' ' << x.rule << ' ' << x.state << ' '
                  << x.energy << ' ' << x.gap << ' ';
    std::cout << '\n';
}

int main(int argc, char** argv) {
    for (int i=1; i<argc; ++i) capture(std::stoi(argv[i]));
    return !std::cout.flush();
}
