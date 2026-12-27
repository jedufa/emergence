// One selected origin only. Check both duplicated and single strands.
#define ASSEMBLY_TEST
#include "assembly.cpp"

namespace {
constexpr unsigned selected_seed=3670000003u;
struct Variants {
    Circuit net[4];
    int scores[4]{};
};

struct Dosage : Assembly {
    std::vector<Variants> variants=std::vector<Variants>(kCapacity);
    Habitat env{selected_seed,energy,1,1023,60};
    int found{};

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Assembly::birth(z,j,e,key);
        if (kind[j]!=assembled_unique) return;
        auto& v=variants[j];
        const auto& g=z.genes[j];
        for (int i=0;i<4;++i) {
            Pair pair;
            pair.reset(0);
            pair.copy[0]=g.copy[i%2];
            if (i<2) pair.copy[1]=pair.copy[0];
            v.net[i].express(pair,false);
            v.scores[i]=battery(z,j,key,v.net[i]);
        }
    }

    void contrasts(Arena& z,int added) {
        if (!added) return;
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        const auto t=z.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(z.w.header(),t);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,t,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && kind[j]==assembled_unique) {
            const auto& c=z.net[j];
            ReadingCounts q;
            int adj[kActions];
            c.scores(c.h.data(),z.env.gain,adj);
            inspect(z,env,j,row,key,adj,q);
            if (!q.favors) continue;
            const auto& h=z.record[j];
            const int amount=std::abs(h.amounts[(h.age-1)%2]);
            const auto& v=variants[j];
            const auto& options_at_birth=options[j];
            const auto& birth=options_at_birth.birth;
            const int selected=2*birth.a+birth.b;
            int gain[10],loss[10];
            bool intersection=true;
            for (int k=0;k<10;++k) {
                const auto& net=k<6 ? options_at_birth.circuits[k] : v.net[k-6];
                auto action=[&](int direction) {
                    int val[128],score[kActions];
                    h.replay(net,limit,val,128,2,h.back(1)+1-direction*amount);
                    net.scores(val,z.env.gain,score);
                    return controller_action(row,j,memory::mask,key,0,score);
                };
                gain[k]=action(1);
                loss[k]=action(-1);
                if (k<6 && (gain[k]==5 && loss[k]!=5)!=(k==selected)) intersection=false;
            }
            if (!intersection) continue;
            ++found;
            --added;
            const auto& s=z.genes[j].copy;
            int mismatches=0;
            const int shared=std::min(s[0].bases.size(),s[1].bases.size());
            for (int i=0;i<shared;++i) mismatches+=s[0].read(i)!=s[1].read(i);
            std::cout << "probe," << t+1 << ',' << z.w.ids()[j] << ',' << z.w.positions()[j]
                      << ',' << h.back(1) << ',' << selected << ',' << s[0].size
                      << ',' << s[1].size << ',' << mismatches;
            for (int x:v.scores) std::cout << ',' << x;
            for (int x:gain) std::cout << ',' << x;
            for (int x:loss) std::cout << ',' << x;
            std::cout << '\n';
        }
        assert(!added);
    }

    void after(Arena& z,std::uint64_t t) {
        const int before=both;
        Assembly::after(z,t);
        contrasts(z,both-before);
    }
};
}

int main() {
    auto z=create(selected_seed,forager,true,true,rule);
    Dosage d;
    Test test;
    test.inspect=true;
    for (int part=1;part<=28;++part) {
        d.before(*z,part);
        d.contrasts(*z,d.both);
        const auto q=play(*z,d.env,part<=24 ? 2400 : 3600,part<=24 ? 144 : 384,true,test,d);
        std::cout << "window," << part << ',' << d.both;
        q.emit();
    }
    assert(d.found==47);
    return std::cout.flush() ? 0 : 1;
}
