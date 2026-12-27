// An intact replay with all new rows blank. Evaluate the final snapshot only.
#include "../growth/field.hpp"
using namespace growth;
using std::string;

int main() {
    constexpr unsigned seed=3560424555u;
    const Habitat env(seed,signal,7,1023,60);
    auto z=std::make_unique<Arena>(seed,Rule{1,12,24,24,8,false,false},60,64);
    Test t;
    t.inspect=true;
    for (int i=1;i<=28;++i) {
        const auto start=z->w.header()[kNextAbsoluteTick];
        const bool source=i<=24;
        auto q=run(*z,env,source ? 2400 : 3600,source ? 336 : 768,true,t);
        std::cout << seed << ",12," << (source ? "source" : "hard") << ','
                  << (source ? i : i-24) << ',' << start;
        q.emit();
    }
    auto& w=z->w;
    const auto tick=w.header()[kNextAbsoluteTick];
    assert(tick==72000 && z->live()==497);
    const auto key=rng_tick_key(w.header(),tick);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,w.row,kStateBytes);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int s=0;s<kSites;++s) (void)update_site(row,s,tick,key,memory::mask,nullptr,false);
    std::cerr << "uid,age,width,depth,lag,pairs,different,favors,avoids\n";
    for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
        const auto& c=z->net[j];
        const auto& h=z->record[j];
        if (h.age<12) continue;
        int choice[4096],factual=0,adj[kActions];
        for (int k=0;k<12;++k) {
            assert(abs(h.back(k+1))==1);
            if (h.back(k+1)>0) factual|=1<<k;
        }
        for (int x=0;x<4096;++x) {
            int v[2][12]{};
            for (int k=11;k>=0;--k)
                c.apply(v[(k+1)%2],v[k%2],(x&(1<<k)) ? 1 : -1);
            if (x==factual) assert(std::equal(c.h.begin(),c.h.end(),v[0]));
            c.scores(v[0],z->env.gain,adj);
            choice[x]=controller_action(row,j,memory::mask,key,0,adj);
        }
        const int depth=c.depth();
        for (int k=0;k<12;++k) {
            int differences=0,safe=0,unsafe=0;
            for (int x=0;x<4096;++x) if (!(x&(1<<k))) {
                int a=choice[x],b=choice[x|(1<<k)];
                differences+=a!=b;
                safe+=a!=5 && b==5;
                unsafe+=a==5 && b!=5;
            }
            if (k>=depth) assert(!differences);
            std::cerr << w.ids()[j] << ',' << h.age << ',' << c.size() << ',' << depth
                      << ',' << k+1 << ",2048," << differences << ',' << safe << ',' << unsafe << '\n';
        }
    }
}
