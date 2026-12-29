// Change the destination of the later proposal that displaced a gain.
#include "source.hpp"
#define main timing_driver
#include "trial.cpp"
#undef main

namespace {
struct Events {
    Endpoint after, terminal;
};
Events track(Pool p, Streams s, const Gain& g, bool restore_parent) {
    if (restore_parent && p.marks[g.actual.slot]) {
        p.cells[g.actual.slot].g=g.original;
        p.marks[g.actual.slot]=kin|entrant;
    }
    int length=cuts[2]-g.born;
    if (p.measure().family) run(p,s,std::min(follow,length),true);
    Endpoint after=length<follow ? Endpoint{-1,-1,-1} : p.measure();
    if (length>follow && after.family) run(p,s,length-follow,true);
    return {after,p.measure()};
}

// The prefix includes the focal birth and any intervening placements.
// The suffix begins just after the proposal that displaced the newborn.
void redirects(const Pool& p, const Streams& draws, const Batch& queue, const Gain& g) {
    int k=0;
    while (k<queue.nk && queue.kids[k].id!=g.overwritten_by) ++k;
    assert(k>0 && k<queue.nk);
    const auto& displacer=queue.kids[k];
    Batch prefix=queue, suffix;
    prefix.nk=k;
    for (int i=k+1; i<queue.nk; ++i) suffix.kids[suffix.nk++]=queue.kids[i];
    Pool full=p;
    Streams tape=draws;
    place(full,tape,prefix);
    assert(prefix.nf==0 && full.live==N && full.ids[g.actual.slot]==g.id);
    assert(fields(full.cells[g.actual.slot])==fields(g.baby));
    int actual=tape.space(N);
    assert(actual==g.actual.slot);
    for (int dest=0; dest<N; ++dest) {
        Pool arm=full;
        Streams s=tape;
        int previous=arm.ids[dest];
        ++arm.counts.replaced;
        arm.ids[dest]=displacer.id;
        arm.cells[dest]=displacer.cell;
        arm.marks[dest]=displacer.mark;
        Batch rest=suffix;
        place(arm,s,rest);
        assert(s.state()==g.tail->state());
        if (dest==actual) equal(arm,g.actual.pool);
        auto edited=track(arm,s,g,false);
        auto parent=track(arm,s,g,true);
        std::cout << "D " << dest << ' ' << previous << ' ' << arm.measure().root
                  << edited.after << edited.terminal << parent.after << parent.terminal << '\n';
    }
}

void all_destinations(int donor) {
    Gain g;
    Endpoint last=history(donor,&g,nullptr);
    assert(g.id && g.born==g.end && g.overwritten_by>g.id && !last.family);
    std::cout << "G " << donor << ' ' << g.id << ' ' << g.parent << ' ' << g.born << ' '
              << g.actual.slot << ' ' << g.overwritten_by << ' ' << g.original << ' '
              << g.baby.g << ' ' << g.baby.sign << ' ' << g.baby.rule << '\n';
    // Replay to the unsettled proposal queue. Independently compare
    // the whole settled world to the historical branch in redirects().
    auto s=Streams::archived(donor);
    Random init(98255150000ULL+donor);
    Pool p;
    for (int j=0; j<N; ++j) {
        int a=legal[init(6)];
        int b=legal[init(6)];
        p.cells[j]={duplicate(a,b,init(4096)),2*s.signs(2)-1,s.signs(2)};
        p.ids[j]=j+1;
    }
    Batch b;
    Gain check;
    while (p.tick<g.born) {
        b.nk=b.nf=0;
        decide(p,s,b,&check);
        if (p.tick<g.born) place(p,s,b);
    }
    assert(check.id==g.id && check.parent==g.parent);
    redirects(p,s,b,g);
}
} // namespace

int main(int argc, char** argv) {
    if (argc<2) return 1;
    std::ios::sync_with_stdio(false);
    for (int i=1; i<argc; ++i) all_destinations(std::stoi(argv[i]));
    return !std::cout.flush();
}
