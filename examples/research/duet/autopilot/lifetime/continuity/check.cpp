#include "../../../experience/duplication/recurrence/experiment.cpp"

namespace {
struct ContinuationTotals {
    long ticks{},decisions{},births{},paid{};
    void add(const ReadingCounts& c, const Loop& w) {
        ticks+=c.ticks; decisions+=c.decisions; births+=c.births; paid+=w.q.paid;
    }
    bool operator==(const ContinuationTotals&) const=default;
};
void compare(const Arena& a,const Arena& b,const Loop& r,const Loop& s) {
    assert(!std::memcmp(a.w.row,b.w.row,kStateBytes));
    assert(a.by_id==b.by_id);
    for (int j=0;j<kCapacity;++j) if (a.w.alive(j)) {
        const auto& x=a.genes[j]; const auto& y=b.genes[j];
        for (int k=0;k<2;++k) {
            assert(x.copy[k].bases==y.copy[k].bases && x.copy[k].size==y.copy[k].size);
            assert(r.family[j].side[k]==s.family[j].side[k]);
        }
        assert(!std::memcmp(x.silent,y.silent,sizeof(x.silent)));
        assert(a.net[j].h==b.net[j].h && r.family[j].twin==s.family[j].twin);
        const auto& t=a.record[j]; const auto& u=b.record[j];
        assert(t.age==u.age && t.value==u.value && t.stored==u.stored);
        for (int k=0;k<2;++k) {
            assert(t.sites[k]==u.sites[k] && t.amounts[k]==u.amounts[k] && t.fees[k]==u.fees[k]);
        }
    }
    assert(r.eligible==s.eligible && r.donated==s.donated && r.inherited==s.inherited &&
           r.lost==s.lost && r.placed==s.placed && r.twin_checks==s.twin_checks &&
           r.diagonals==s.diagonals && r.checks==s.checks && r.observations==s.observations &&
           r.older==s.older && r.before_delta==s.before_delta && r.score_delta==s.score_delta &&
           r.action_delta==s.action_delta && r.first==s.first && r.example==s.example);
}
ContinuationTotals play_part(Arena& z,Loop& w,const Habitat& env,int count) {
    w.q={}; Test test; test.inspect=true;
    const auto c=play(z,env,count,144,true,test,w);
    assert(c.checks==w.q.audited && w.closed);
    ContinuationTotals t; t.add(c,w); return t;
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    unsigned seed; if (!(std::cin>>seed)) return 2;
    diagonal::enabled=true; gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto w=std::make_unique<Loop>(std::string(argv[1])+".base");
    w->pool=true; w->mode=1;
    for (int k=0;k<4;++k) (void)play_part(*z,*w,env,2400);
    const auto prefix=z->w.header()[kNextAbsoluteTick];
    auto full=std::make_unique<Arena>(*z);
    auto full_observer=std::make_unique<Loop>(*w);
    const auto whole=play_part(*full,*full_observer,env,128);
    keep_state(*full,std::string(argv[1])+".full");
    for (int split:{1,63,127}) {
        auto first=std::make_unique<Arena>(*z);
        auto first_observer=std::make_unique<Loop>(*w);
        const auto t=play_part(*first,*first_observer,env,split);
        auto resumed=std::make_unique<Arena>(*first);
        auto resumed_observer=std::make_unique<Loop>(*first_observer);
        const auto u=play_part(*resumed,*resumed_observer,env,128-split);
        const ContinuationTotals sum{t.ticks+u.ticks,t.decisions+u.decisions,t.births+u.births,t.paid+u.paid};
        assert(sum==whole);
        compare(*full,*resumed,*full_observer,*resumed_observer);
        keep_state(*resumed,std::string(argv[1])+".split"+std::to_string(split));
        std::cout<<seed<<','<<prefix<<','<<split<<','<<whole.ticks<<','<<whole.decisions
                 <<','<<whole.births<<','<<whole.paid<<','<<t.births<<','<<u.births<<'\n';
    }
}
