// Use the timing driver with a different recognition predicate. Keep evolution
// unmodified. The selector only determines where to attach a family label.
#include "source.hpp"

bool lost_rule(Word g) {
    constexpr Word ref=361714333728719372ULL;
    struct State {int left,right,allow_blank;};
    State nodes[32]={{0,0,0}};
    unsigned seen=1;
    int n=1;
    for(int i=0;i<n;++i) {
        auto [a,b,blank]=nodes[i];
        for(int cue=-1;cue<=1;++cue) {
            if(!cue && !blank)continue;
            int x=3*a+cue+1, y=3*b+cue+1;
            int take=(g>>x)&1;
            if(take!=int((ref>>y)&1))return false;
            for(int good=0;good<=int(take && cue!=0);++good) {
                int u=transition(g,x,good), v=transition(ref,y,good);
                int ready=cue!=0;
                unsigned bit=1u<<(16*ready+4*u+v);
                if(!(seen&bit)) {
                    seen|=bit;
                    nodes[n++]={u,v,ready};
                }
            }
        }
    }
    return true;
}

#define exact lost_rule
#define main historical_trials
#include "trial.cpp"
#undef main
#undef exact

namespace {
void matched(Pool p, const Gain& g, int id, int age, Word neutral) {
    // At cutoff there can be surviving relatives of the historical entrant.
    // The intervention marks only the newly introduced family.
    p.marks.fill(0);
    for(int r=0;r<32;++r) {
        Word base=854300000000000ULL+1024ULL*id+16*r;
        Streams tape{Random(base+1),Random(base+2),Random(base+3),Random(base+4),Random(base+5)};
        std::cout << "V " << age << ' ' << r;
        for(Word word:{g.baby.g,g.original,neutral}) {
            if(!age && !g.actual.retained()) {
                std::cout << Endpoint{} << Endpoint{};
                continue;
            }
            Pool current=p;
            Streams draws=tape;
            introduce(current,g.actual.slot,g,word);
            run(current,draws,512,true);
            auto first=current.measure();
            if(first.family)run(current,draws,4096-512,true);
            std::cout << first << current.measure();
        }
        std::cout << '\n';
    }
}

void study(int id) {
    Gain g;
    Stages backgrounds;
    auto last=history(id,&g,&backgrounds);
    std::cout << "L " << id << ' ' << g.id;
    if(!g.id) {std::cout << '\n';return;}
    Word neutral=silent(g.original);
    std::cout << ' ' << g.parent << ' ' << g.born << ' ' << g.original << ' '
              << g.baby.g << ' ' << neutral << ' ' << g.baby.sign << ' ' << g.baby.rule
              << ' ' << g.actual.slot << ' ' << g.actual.options << ' ' << g.actual.retained()
              << ' ' << g.other.slot << ' ' << g.other.retained()
              << ' ' << g.end << ' ' << g.reason << ' ' << g.overwritten_by
              << g.after << last << '\n';
    if(g.actual.retained())assert(fields(g.actual.pool.cells[g.actual.slot])==fields(g.baby));
    assert(!last.chain);
    matched(g.actual.pool,g,id,0,neutral);
    if(g.born>4096 && backgrounds[0].live && backgrounds[2].live) {
        matched(backgrounds[0],g,id,4096,neutral);
        matched(backgrounds[2],g,id,65536,neutral);
    }
}
}
int main(int argc, char** argv) {
    if(argc!=2)return 1;
    std::ios::sync_with_stdio(false);
    study(std::stoi(argv[1]));
    return !std::cout.flush();
}
