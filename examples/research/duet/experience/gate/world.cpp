// The same host, controller, uptake, hazard, inheritance and occupancy layout as fertility.
#include "flow.hpp"
#include "../upkeep/episode.hpp"
using namespace upkeep;
using std::string;

namespace {
bool tape=false;

void write_bytes(const void* ptr,std::size_t n) {
    if (tape && std::fwrite(ptr,1,n,stderr)!=n) std::abort();
}

struct Study : Bill {
    opportunity::Ledger flow;
    Study(): Bill{0,false} {}
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Bill::birth(z,j,e,key);
#ifndef ORIGINAL
        // At this point the actual family transfer has been rebalanced.
        const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        for (auto uid:{e.parent_a_id,e.parent_b_id}) {
            const int p=z.by_id.at(uid);
            assert(flow.expected[p]>0 && energy[p]==flow.expected[p]);
            flow.expected[p]=0;
        }
        assert(energy[j]==30);
#endif
    }
    void after(Arena& z,std::uint64_t) {
        if (tape) for (const auto& event:z.w.events)
            if (event.event_kind) write_bytes(&event,sizeof(event));
    }
};

struct Source {
    unsigned seed;
    int early, late, cap, neighbors;
    void measure(Arena& z,Study& bill,const string& phase,int part) const {
        auto& f=bill.flow;
        const bool mild=phase=="source";
        const int seats=mild ? cap:512, radius=mild ? neighbors:4;
        const int threshold=mild ? (part<=12 ? early:late):60;
        auto& g=opportunity::current;
        g.ledger=&f;
        g.capacity=seats;
        g.neighbors=radius;
        g.offset=seed%1021u;
        g.inspect=mild;
        f.reset();
        bill.q={};
        const auto start=z.w.header()[kNextAbsoluteTick];
        const int living=z.live();
        Test test;
        if (phase=="short") {
            test.keep=2;
            test.pad=true;
        } else test.inspect=true;
        const Habitat env(seed,interleaved,2,limit,threshold);
        const auto c=play(z,env,mild ? 2400:3600,mild ? 144:384,true,test,bill);
        int families=0, nonfounders=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            bill.q.zero_width+=z.net[j].size()==0;
            bill.q.at_cap+=z.net[j].size()==6;
#ifndef ORIGINAL
            const auto id=z.w.ids()[j];
            families+=f.bred.at(id);
            nonfounders+=f.bred.at(id) && id>256;
#endif
        }
        assert(c.checks==bill.q.audited && start+c.ticks==z.w.header()[kNextAbsoluteTick]);
#ifndef ORIGINAL
        assert(families==f.living_parents && nonfounders==f.living_new_parents);
        assert(f.q.died==living+c.births-c.active && f.q.delivered==c.births);
        assert(f.q.live==c.decisions-f.q.died);
        assert(f.q.live+f.q.free_before==seats*c.ticks);
        assert(f.q.free_before-f.q.free_after==c.births);
        assert(c.active<=seats);
        for (auto expected:f.expected) assert(!expected);
        if (mild) {
            const auto& factual=f.alt[2*(threshold==60)+(radius==8)];
            assert(factual.births==factual.same_pair && factual.births==factual.same_site);
            for (int k:{0,1}) assert(f.alt[k].edges>=f.alt[k+2].edges);
            for (int k:{0,2}) assert(f.alt[k].edges<=f.alt[k+1].edges);
        }
#endif
        write_bytes(z.w.row,kStateBytes);
        std::cout<<early<<','<<late<<','<<cap<<','<<neighbors<<','<<families<<','<<nonfounders<<',';
        f.q.emit();
        for (const auto& a:f.alt) a.emit();
        std::cout<<seed<<','<<threshold<<','<<phase<<','<<part<<','<<start
                 <<','<<bill.first_unit<<','<<bill.first_deep;
        bill.q.emit();
        c.emit();
    }
    void finish(Arena& z,Study& bill) const {
        {
            auto w=std::make_unique<Arena>(z);
            auto copy=bill;
            for (int i=1;i<=4;++i) measure(*w,copy,"short",i);
        }
        for (int i=1;i<=4;++i) measure(z,bill,"hard",i);
    }
};
}

int main() {
    Source s{};
    int record;
    if (!(std::cin>>s.seed>>s.early>>s.late>>s.cap>>s.neighbors>>record)) return 2;
    if ((s.early!=40 && s.early!=60) || (s.late!=40 && s.late!=60) ||
        (s.cap!=384 && s.cap!=512) || (s.neighbors!=4 && s.neighbors!=8) ||
        (record!=0 && record!=1)) return 2;
#ifdef ORIGINAL
    if (s.cap!=512 || s.neighbors!=4) return 2;
#endif
    tape=record==1;
    auto z=create(s.seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    Study bill;
    write_bytes(z->w.row,kStateBytes);
    for (int i=1;i<=24;++i) s.measure(*z,bill,"source",i);
    s.finish(*z,bill);
    return std::cout.flush() && std::fflush(stderr)==0 ? 0:1;
}
