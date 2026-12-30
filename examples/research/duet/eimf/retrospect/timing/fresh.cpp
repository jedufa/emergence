// Frozen prospective study. No archive IDs. Compile with the exact D2 simulator.
#include "source.hpp"
#define main historical_trials
#include "trial.cpp"
#undef main

namespace {
void measure_pair(Pool p, Streams s, const Gain& g, Word word) {
    introduce(p,g.actual.slot,g,word);
    run(p,s,follow,true);
    auto short_term=p.measure();
    std::cout << short_term;
    if(short_term.family)run(p,s,4096-follow,true);
    std::cout << p.measure();
}

void pair_run(int donor, int target) {
    // Baseline directly calls the uninstrumented simulator from sim.cpp.
    simulate(donor,1,1);
    simulate(target,1,1);
    Gain g;
    Stages backgrounds;
    auto last=history(donor,&g,nullptr);
    history(target,nullptr,&backgrounds);
    std::cout << "F " << donor << ' ' << target << ' ' << g.id;
    if(!g.id) {std::cout << '\n';return;}
    Word neutral=silent(g.original);
    std::cout << ' ' << g.parent << ' ' << g.born << ' ' << g.original << ' '
              << g.baby.g << ' ' << neutral << ' ' << g.baby.sign << ' ' << g.baby.rule
              << ' ' << g.actual.slot << ' ' << g.actual.options << ' ' << g.actual.retained()
              << ' ' << g.other.slot << ' ' << g.other.retained()
              << ' ' << g.end << ' ' << g.reason << ' ' << g.overwritten_by
              << g.after << last << '\n';
    if(!backgrounds[0].live || !backgrounds[2].live)return;
    for(int age:{0,2}) {
        const auto& p=backgrounds[age];
        for(int r=0;r<16;++r) {
            Streams tape=Streams::fresh(donor,r);
            std::cout << "Y " << p.tick << ' ' << r;
            for(Word w:{g.baby.g,g.original,neutral})measure_pair(p,tape,g,w);
            // Undo before the first update and require equality including all RNGs.
            std::cout << ' ' << control(p,tape,g.actual.slot,g) << '\n';
        }
    }
}
}
int main(int argc, char** argv) {
    if(argc!=2)return 1;
    int index=std::stoi(argv[1]);
    if(index<0 || index>=1024)return 1;
    std::ios::sync_with_stdio(false);
    pair_run(18075024+index,18074000+index);
    return !std::cout.flush();
}
