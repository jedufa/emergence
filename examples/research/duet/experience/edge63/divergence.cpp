// Locate the first native effects of the birth edit under the source climate.
// Recompute the impending action on a private pre-action world in both paths.
#define EDGE_OBSERVE
#include "edge.cpp"
namespace {
struct Choices {
    int uid[kCapacity]{},action[kCapacity]{},site[kCapacity]{},energy[kCapacity]{};
    explicit Choices(Arena& z) {
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        const auto t=z.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(z.w.header(),t);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,t,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.net[j];
            int adj[kActions];
            g.scores(g.h.data(),96,adj);
            adjust_constant(row,j,1,adj);
            uid[j]=z.w.ids()[j];
            action[j]=controller_action(row,j,memory::mask,key,0,adj);
            site[j]=z.w.positions()[j];
            energy[j]=field<std::int16_t>(row,kEnergyOffset)[j];
        }
    }
};

void same(Arena& a,Arena& b) {
    assert(!std::memcmp(a.w.row,b.w.row,kStateBytes));
    for (int j=0;j<kCapacity;++j) if (a.w.alive(j)) {
        for (int h:{0,1}) assert(a.genes[j].copy[h].bases==b.genes[j].copy[h].bases);
        assert(a.net[j].h==b.net[j].h);
        assert(a.record[j].age==b.record[j].age);
        for (int k=1;k<=std::min(a.record[j].age,6);++k)
            assert(a.record[j].back(k)==b.record[j].back(k));
    }
}
}
int main() {
    const Habitat env(seed,energy,1,1023,60);
    Test test;
    test.constant=1;
    test.inspect=true;
    auto a=create(seed,bare,false,false,rule);
    Watch left(intact);
    auto step=[&](Arena& z,Watch& w,int count){
        const auto q=play(z,env,count,144,true,test,w);
        assert(q.ticks==count);
    };
    for (int i=0;i<20;++i) step(*a,left,2400);
    auto b=std::make_unique<Arena>(*a);
    Watch right=left;
    right.arm=prevent;
    auto full_a=std::make_unique<Arena>(*a);
    auto full_b=std::make_unique<Arena>(*b);
    Watch direct_a=left,direct_b=right;
    step(*full_a,direct_a,2400);
    step(*full_b,direct_b,2400);
    step(*full_a,direct_a,2400);
    step(*full_b,direct_b,2400);
    std::cout << std::unitbuf;
    bool decision=false;
    int row_difference=0,birth=0,death=0,population=0;
    std::cout << "measure,end,uid,site,before,intact,prevent\n";
    for (int t=48001;t<=52800;++t) {
        if (t>tick && !decision) {
            Choices x(*a),y(*b);
            for (int j=0;j<kCapacity;++j) {
                assert(x.uid[j]==y.uid[j]);
                if (x.action[j]==y.action[j]) continue;
                assert(x.energy[j]==y.energy[j] && x.site[j]==y.site[j]);
                std::cout << "action," << t << ',' << x.uid[j] << ',' << x.site[j] << ','
                          << x.energy[j] << ',' << x.action[j] << ',' << y.action[j] << '\n';
                decision=true;
            }
        }
        step(*a,left,1);
        step(*b,right,1);
        if (!row_difference && std::memcmp(a->w.row,b->w.row,kStateBytes)) {
            row_difference=t;
            assert(decision);
            std::cout << "native_row," << t << ",,,,,\n";
        }
        auto compare=[&](int& when,const char* name,int i) {
            auto x=a->w.header()[i], y=b->w.header()[i];
            if (when || x==y) return;
            when=t;
            std::cout << name << ',' << t << ",,,," << x << ',' << y << '\n';
        };
        compare(birth,"cum_births",kBirthCount);
        compare(death,"cum_deaths",kDeathCount);
        compare(population,"population",kActiveCount);
    }
    assert(decision && row_difference && birth && death);
    same(*a,*full_a);
    same(*b,*full_b);
    return std::cout.flush() ? 0 : 1;
}
