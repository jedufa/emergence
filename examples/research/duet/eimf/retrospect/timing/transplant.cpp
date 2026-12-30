// Reuse the digest-pinned D2 timing physics and controls unchanged.
#include "source.hpp"
#define main timing_driver
#include "trial.cpp"
#undef main

namespace {
constexpr int pool_id = 6000154, common_slot = 57;
struct Arrival {
    int tick, serial;
    int parent=0;
    Word original=0;
    Cell newborn{};
    Anchor anchor{};
    std::optional<Streams> tail{};
    Endpoint after{}, last{};
};

// A paying decision adds six energy. A subsequent division removes 64.
// Thus the birth queue corresponds exactly to the slots with delta -58.
void identify(Arrival& a, const Pool& before, const Pool& p, Batch& b) {
    int k=0;
    for (int j=0; j<N; ++j) {
        if (p.cells[j].energy!=before.cells[j].energy-58) continue;
        assert(k<b.nk);
        Birth& baby=b.kids[k++];
        if (baby.id!=a.serial) continue;
        a.parent=before.ids[j];
        a.original=before.cells[j].g;
        a.newborn=baby.cell;
        assert(!exact(a.original) && exact(a.newborn.g));
        baby.mark=kin|continuous|entrant;
    }
    assert(k==b.nk && a.parent);
}

void capture(std::array<Arrival,2>& arrivals) {
    auto s=Streams::archived(pool_id);
    Random init(98255150000ULL+pool_id);
    Pool p;
    for (int j=0; j<N; ++j) {
        int a=legal[init(6)];
        int b=legal[init(6)];
        p.cells[j]={duplicate(a,b,init(4096)),2*s.signs(2)-1,s.signs(2)};
        p.ids[j]=j+1;
    }
    Batch b;
    for (int cut:cuts) {
        while (p.tick<cut && p.live) {
            Arrival* arrival=nullptr;
            for (auto& a:arrivals) if (p.tick+1==a.tick) arrival=&a;
            Pool before;
            if (arrival) before=p;
            b.nk=b.nf=0;
            decide(p,s,b,nullptr);
            if (arrival) {
                auto& a=*arrival;
                assert(!before.measure().family);
                identify(a,before,p,b);
                place(p,s,b,nullptr,&a.anchor);
                a.tail=s;
                bool later=&a==&arrivals[1];
                assert(a.anchor.retained()==later);
                assert(std::count(p.ids.begin(),p.ids.end(),a.serial)==int(later));
                if (later) assert(p.ids[common_slot]==a.serial);
            } else place(p,s,b);
            for (auto& a:arrivals) if (p.tick==a.tick+follow) a.after=p.measure();
        }
        snapshot(pool_id,1,1,cut,p.tick,p.live,p.counts,p.cells);
    }
    assert(arrivals[0].tail && arrivals[1].tail);
    arrivals[1].last=p.measure(); // the first birth was immediately displaced
    for (const auto& a:arrivals)
        std::cout << "B " << a.tick << ' ' << a.serial << ' ' << a.parent << ' '
                  << a.original << ' ' << a.newborn.g << ' ' << silent(a.original) << ' '
                  << a.newborn.sign << ' ' << a.newborn.rule << ' ' << a.anchor.slot << ' '
                  << a.anchor.displaced << ' ' << a.anchor.overwritten_by << ' '
                  << a.anchor.pool.ids[common_slot] << a.after << a.last << '\n';
}

Streams transplant_stream(int r) {
    Word base=832761000000000ULL+16*r;
    return {Random(base+1),Random(base+2),Random(base+3),Random(base+4),Random(base+5)};
}

void transplant(const std::array<Arrival,2>& arrivals, int trials) {
    Gain g;
    for (int r=-1; r<trials; ++r) for (const auto& crowd:arrivals) {
        const Pool& p=crowd.anchor.pool;
        Streams s=r<0 ? *crowd.tail : transplant_stream(r);
        g.baby=arrivals[0].newborn;
        std::cout << "A " << r << ' ' << p.tick << ' ' << control(p,s,common_slot,g) << '\n';
        for (int sign:{-1,1}) for (int regime:{0,1}) for (const auto& table:arrivals) {
            g.baby={table.newborn.g,sign,regime};
            std::cout << "D " << r << ' ' << p.tick << ' ' << sign << ' ' << regime
                      << ' ' << table.serial;
            for (Word w:{g.baby.g,table.original,silent(table.original)})
                std::cout << outcome(p,s,common_slot,g,w);
            std::cout << '\n';
        }
    }
}
#include "divergence.hpp"
} // namespace

int main(int argc, char** argv) {
    if (argc!=2) return 1;
    std::ios::sync_with_stdio(false);
    int trials=std::stoi(argv[1]);
    if (trials<1 || trials>1024) return 1;
    std::array<Arrival,2> arrivals{{{25817,80529},{40437,135407}}};
    capture(arrivals);
    transplant(arrivals,trials);
    explain(arrivals,0,678);
    explain(arrivals,1,753);
    return !std::cout.flush();
}
