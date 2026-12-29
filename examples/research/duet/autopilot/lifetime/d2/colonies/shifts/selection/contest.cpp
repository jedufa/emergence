// Short paired continuations of a naturally encountered newborn in its colony.
#include "source.hpp"
#include <algorithm>
#include <stdexcept>

namespace intervention {
constexpr int tapes=8;
using Tag = unsigned char;
constexpr Tag other=0, founder=1, descendant=2;
struct Inputs {
    Word location;
    int cue, change, edit, sign, mode;
    bool gap;
};

using Tape = std::vector<std::array<Inputs,N>>;
Tape make_tape(int id,int k) {
    // All values are assigned to a tick and a slot before either world acts.
    // In particular, child inputs use the slot that produced the child.
    Random draws(9811000000000ULL+16ULL*id+k);
    Tape tape(horizon);
    for (auto& step : tape) for (auto& e : step) {
        e.cue = 2*draws(2)-1;
        e.gap = draws(5)==0;
        e.change = draws(16);
        e.edit = draws(4)==0 ? draws(60) : -1;
        e.sign = 2*draws(2)-1;
        e.mode = draws(2);
        e.location = draws.core();
    }
    return tape;
}

int position(Word raw,int n,Random& extra) {
    // Match the source rejection law even for non-power-of-two vacancies.
    // Keep an independent fallback so rejection cannot shift the tape.
    Word lower=(Word(0)-n)%n;
    return raw>=lower ? int(raw%n) : extra(n);
}

struct Score {
    int births=0, death=0, displaced=0, alive=0, family=0, turns=0;
    std::array<int,horizon> observations{};
    void emit() const {
        std::cout << ' ' << births << ' ' << death << ' ' << displaced << ' '
                  << alive << ' ' << family << ' ' << turns;
    }
};
struct Child {
    Cell newborn;
    Tag tag;
    Word location;
};

Score simulate(World pop, int focal, Word g, int start, int q, const Tape& tape, Word seed) {
    Score out;
    if (focal==-1) {
        out.displaced=1;
        return out;
    }
    assert(pop[focal].state==0 && pop[focal].energy==64 && !pop[focal].gap);
    pop[focal].g=g;
    pop[focal].sign=2*(start&1)-1;
    pop[focal].rule=start>>1;
    std::array<Tag,N> family{};
    family[focal]=founder;
    std::array<int,N> vacant;
    std::array<Child,N> queue;
    Random extra(seed);

    for (const auto& step : tape) {
        int free=0, children=0;
        for (int j=0; j<N; ++j) {
            Cell& x=pop[j];
            if (x.energy<=0) {
                vacant[free++]=j;
                continue;
            }
            const auto& e=step[j];
            bool marked=family[j]==founder;
            int cue=0;
            if (x.gap) {
                x.rule ^= e.change < (marked ? q : 1);
                if (x.rule) x.sign = -x.sign;
                x.gap=false;
            } else {
                cue=e.cue;
                x.gap=e.gap;
            }
            int bit=3*x.state+1+cue;
            int eat=(x.g>>bit)&1;
            int net=eat ? (cue==x.sign ? 6 : -10) : -1;
            if (marked) {
                assert(j==focal);
                out.observations[out.turns++]=cue+1+3*(x.sign==1)+6*x.rule;
            }
            x.energy+=net;
            if (x.energy<=0) {
                out.death+=marked;
                family[j]=other;
                vacant[free++]=j;
                continue;
            }
            x.state=transition(x.g,bit,net>0);
            if (x.energy<128) continue;
            x.energy-=64;
            out.births+=marked;
            Word kid=x.g;
            if (e.edit>=0) {
                Word changed=kid^(Word(1)<<e.edit);
                if (valid(changed)) kid=changed;
            }
            queue[children++]={{kid,e.sign,e.mode},family[j]?descendant:other,e.location};
        }
        for (int j=0; j<children; ++j) {
            const Child& baby=queue[j];
            int dest;
            if (free) {
                int i=position(baby.location,free,extra);
                dest=vacant[i];
                vacant[i]=vacant[--free];
            } else {
                dest=position(baby.location,N,extra);
                out.displaced+=family[dest]==founder;
            }
            pop[dest]=baby.newborn;
            family[dest]=baby.tag;
        }
        if (free==N) break;
    }
    out.alive=family[focal]==founder;
    out.family=N-int(std::count(family.begin(),family.end(),other));
    assert(out.death+out.displaced+out.alive==1 && out.family>=out.alive);
    return out;
}

void pair(int id, int focal, Word parent, Word mutant, const World& pop) {
    assert(!exact(parent) && exact(mutant));
    for (int k=0; k<tapes; ++k) {
        const Tape tape=make_tape(id,k);
        Word reserve=9812000000000ULL+16ULL*id+k;
        for (int s=0; s<4; ++s) for (int q : {1,8}) {
            Score a=simulate(pop,focal,mutant,s,q,tape,reserve);
            Score b=simulate(pop,focal,parent,s,q,tape,reserve);
            int overlap=std::min(a.turns,b.turns);
            if (!std::equal(a.observations.begin(),a.observations.begin()+overlap,
                            b.observations.begin()))
                throw std::logic_error("focal histories diverged before removal");
            std::cout << id << ' ' << k << ' ' << s << ' ' << q;
            a.emit();
            b.emit();
            std::cout << '\n';
        }
    }
}

void selftest() {
    World pop{};
    // Two direct births and one grandchild when the first child divides on tick 22.
    for (auto& x : pop) x.energy=0;
    pop[0]={1,-1,0};
    Tape tape(22);
    for (auto& step : tape) for (auto& e : step) e={12345,-1,2,-1,-1,0,false};
    Score a=simulate(pop,0,1,0,1,tape,0);
    Score b=simulate(pop,0,1,1,1,tape,0);
    assert(a.births==2 && a.alive && a.family==4 && a.turns==22);
    assert(!b.births && b.death && b.turns==7 && !b.family);
    // When all produce and choose slot zero, the focal is displaced by
    // its own child, itself immediately displaced by the next newborn.
    for (auto& x : pop) x={1,-1,0};
    for (auto& e : tape[10]) e.location=0;
    tape.resize(11);
    Score c=simulate(pop,0,1,0,1,tape,0);
    assert(c.births==1 && c.displaced && !c.family && c.turns==11);
    Score d=simulate(pop,-1,1,0,1,tape,0);
    assert(!d.births && d.displaced && !d.turns);
    assert(exact(878175086299854945ULL));
    assert(!exact(878175086299854945ULL^(Word(1)<<13)));
    std::cout << "ok\n";
}
} // namespace intervention

int main(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="--check") {
        intervention::selftest();
        return 0;
    }
    if (argc==4 && std::string(argv[1])=="--inputs") {
        auto tape=intervention::make_tape(std::stoi(argv[2]),std::stoi(argv[3]));
        for (const auto& step : tape) for (const auto& e : step) {
            std::cout << e.location << ' ' << e.cue << ' ' << e.change << ' ' << e.edit
                      << ' ' << e.sign << ' ' << e.mode << ' ' << e.gap << '\n';
        }
        return !std::cout.flush();
    }
    int id, focal, parent, sibling, slot, sign, rule;
    Word original,edited;
    while (std::cin>>id) {
        std::cin>>focal>>parent>>sibling>>slot>>sign>>rule>>original>>edited;
        for (int i=0,v; i<8; ++i) std::cin>>v;
        World pop{};
        if (slot>=0) {
            assert(slot<N && focal);
            for (auto& x : pop)
                std::cin>>x.g>>x.sign>>x.rule>>x.state>>x.energy>>x.gap;
            assert(pop[slot].g==edited && pop[slot].sign==sign && pop[slot].rule==rule);
        }
        if (!std::cin) return 1;
        if (focal) intervention::pair(id,slot,original,edited,pop);
    }
    return !(std::cin.eof() && std::cout.flush());
}
