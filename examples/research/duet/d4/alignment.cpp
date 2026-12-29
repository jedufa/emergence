// Read seed/field pairs on stdin. Census the actual native start before tick
// zero. Only the food map moves, sampled at (x+dx,y+dy) with both axes wrapped.
#include "native.hpp"

namespace {
struct Pairs {
    int total{},shared{},safe{},harmful{},mixed{};
    void add(bool same,bool a,bool b) {
        ++total;
        shared+=same;
        safe+=!a && !b;
        harmful+=a && b;
        mixed+=a!=b;
        assert(!same || a==b);
    }
    void emit() const {
        assert(total==safe+harmful+mixed);
        std::cout<<','<<total<<','<<shared<<','<<safe<<','<<harmful<<','<<mixed;
    }
};

void census(unsigned seed,unsigned key) {
    d4::configure({key,true,true,0});
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    auto& w=z->w;
    const auto* traits=field<std::int16_t>(w.row,kExpressedTraitOffset);
    const auto* health=field<std::int16_t>(w.row,kHealthOffset);
    const auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
    const auto* occupied=field<std::uint16_t>(w.row,kOccupancyOffset);
    const auto* pos=w.positions();
    const d4::Environment env(seed);
    auto sex=[&](int j){ return traits[expressed_trait_index(0,j)]<0; };
    int original=-1;
    for (int dy:{0,1}) for (int dx:{0,1}) {
        int patch[kSites],unsafe=0,unsafe_start=0,wrap=0,equal_health=0;
        bool bad[kSites];
        for (int s=0;s<kSites;++s) {
            const int x=(s%32+dx)%32, y=(s/32+dy)%32;
            patch[s]=(y/2)*16+x/2;
            bad[s]=env.spoiled(32*y+x,0,144);
            const auto v=counter_rng4x32({key,1u},0xd4000001u,patch[s],0,0);
            assert(bad[s]==((v.x^v.y^v.z^v.w)%1024<144));
            unsafe+=bad[s];
        }
        if (original<0) original=unsafe;
        assert(unsafe==original && unsafe%4==0);
        // Count unordered opposite-sex cardinal edges once. They overlap.
        // Energy starts below 60, so these are potential neighbors, not mates.
        Pairs all,indexed;
        for (int j=0;j<kInitialPopulation;++j) {
            const int a=pos[j];
            assert(w.alive(j) && a==(j==34 ? 256 : j) && occupied[a]==j);
            assert(energy[j]==30 && sex(j)==(j%2==0));
            unsafe_start+=bad[a];
            for (int k=j+1;k<kInitialPopulation;++k) {
                const int b=pos[k];
                if (sex(j)==sex(k) || !sites_are_cardinal_neighbors(a,b)) continue;
                wrap+=std::abs(a%32-b%32)==31 || std::abs(a/32-b/32)==31;
                equal_health+=health[j]==health[k];
                const bool shared=patch[a]==patch[b];
                all.add(shared,bad[a],bad[b]);
                if (j/2==k/2) indexed.add(shared,bad[a],bad[b]);
            }
        }
        assert(w.header()[kNextAbsoluteTick]==0 && !w.header()[kBirthCount]);
        assert(all.total==254 && wrap==8 && all.shared==127);
        assert(indexed.total==127 && indexed.shared==(dx ? 0 : 127));
        std::cout<<seed<<','<<key<<','<<dx<<','<<dy<<','<<unsafe<<','<<unsafe_start
                 <<','<<wrap<<','<<equal_health;
        all.emit();
        indexed.emit();
        std::cout<<'\n';
    }
}
}

int main() {
    std::cout<<"seed,field,dx,dy,harmful_sites,harmful_starts,wrap_pairs,equal_health_pairs,"
               "pairs,shared_patch,both_safe,both_harmful,discordant,"
               "indexed_pairs,indexed_shared_patch,indexed_both_safe,indexed_both_harmful,indexed_discordant\n";
    std::string line;
    int rows=0;
    while (std::getline(std::cin,line)) {
        std::istringstream input(line);
        unsigned seed,key;
        std::string extra;
        if (!(input>>seed>>key) || input>>extra) return 2;
        census(seed,key);
        ++rows;
    }
    return rows && std::cin.eof() && std::cout.flush() ? 0 : 1;
}
