// One-time interventions at the 1,800 checkpoint. All placements are
// permutations of the existing individuals. No offspring or copies are added.
#pragma once
#include "../report.hpp"

namespace {
static_assert(kWorldWidth==32 && kSites==1024 && kCapacity==512);
enum Change { unchanged, translate, scatter, tiles, paired, clear_damage,
              fresh_sites, redistribute, supplement, paired_clear };
constexpr const char* names[] = {"unchanged","translate","scatter","tiles","paired",
                                 "clear","sites","redistribute","supplement","paired_clear"};

bool sex(World& w, int j) {
    return field<std::int16_t>(w.row,kExpressedTraitOffset)[expressed_trait_index(0,j)]<0;
}

struct Placement {
    std::vector<int> slots, shuffled_sites, tile_sites, matched;
    int dx,dy;

    Placement(World& w,unsigned seed) {
        const auto key=make_uint2(seed,1u);
        auto draw=[&](unsigned domain,unsigned id) {
            return counter_rng32(key,domain,id,0,0);
        };
        auto order=[&](unsigned domain,int n) {
            std::vector<std::pair<unsigned,int>> rank;
            for (int j=0;j<n;++j) rank.emplace_back(draw(domain,j),j);
            std::sort(rank.begin(),rank.end());
            std::vector<int> sorted;
            for (auto [bits,j] : rank) sorted.push_back(j);
            return sorted;
        };
        for (int j : order(0x71cf40u,kCapacity)) if (w.alive(j)) slots.push_back(j);
        shuffled_sites=order(0x71cf41u,kSites);
        const int offset=1+int(high_product(draw(0x71cf42u,0),kSites-1));
        dx=offset%32; dy=offset/32;
        const bool rotate=draw(0x71cf42u,1)&1u;
        // A random order of disjoint 2x2 tiles. Use two adjacent sites in
        // each, leaving the other half free for movement and births.
        for (int tile : order(0x71cf43u,kSites/4)) {
            const int flip=draw(0x71cf44u,tile)&1u;
            for (int side : {flip,1-flip}) {
                int x=2*(tile%16)+side, y=2*(tile/16);
                if (rotate) std::swap(x,y);
                tile_sites.push_back(shift(32*y+x));
            }
        }
        // Split a randomized list by expressed mating type only.
        std::vector<int> type[2];
        for (int j : slots) type[sex(w,j)].push_back(j);
        for (std::size_t k=0;k<std::max(type[0].size(),type[1].size());++k)
            for (int s : {0,1}) if (k<type[s].size()) matched.push_back(type[s][k]);
        auto a=slots,b=matched;
        std::sort(a.begin(),a.end()); std::sort(b.begin(),b.end());
        assert(a==b);
    }

    int shift(int site) const {
        return ((site%32+dx)%32)+32*((site/32+dy)%32);
    }

    void move(World& w,Change change) const {
        auto* occ=field<std::uint16_t>(w.row,kOccupancyOffset);
        auto* pos=w.positions();
        std::fill_n(occ,kSites,kEmpty);
        const bool match=change==paired || change==paired_clear;
        const auto& order=match ? matched : slots;
        for (std::size_t i=0;i<order.size();++i) {
            const int j=order[i];
            const int site=change==translate ? shift(pos[j]) :
                           change==scatter ? shuffled_sites[i] : tile_sites[i];
            assert(occ[site]==kEmpty && w.alive(j));
            occ[site]=j;
            pos[j]=site;
        }
    }

    void apply(World& w,World& fresh,Change change) const {
        if (slots.empty()) return;
        auto* h=w.header();
        assert(h[kNextAbsoluteTick]==1800);
        if (change==translate || change==scatter || change==tiles ||
            change==paired || change==paired_clear) move(w,change);
        if (change==clear_damage || change==paired_clear) {
            for (int offset : {kWasteOffset,kEedImpactOffset,kEedPendingOffset})
                std::fill_n(field<std::uint16_t>(w.row,offset),kSites,0);
            h[kEedPendingCount]=0;
        }
        if (change==fresh_sites) {
            // The contiguous site fields exclude occupancy and positions.
            assert(!std::memcmp(w.row+kTerrainOffset,fresh.row+kTerrainOffset,kSites));
            std::memcpy(w.row+kResourceOffset,fresh.row+kResourceOffset,kPositionOffset-kResourceOffset);
            auto* due=field<std::uint64_t>(w.row,kWdlDueOffset);
            h[kWdlDueCount]=h[kJungleActiveCount]=h[kEedPendingCount]=0;
            auto* jungle=field<std::uint8_t>(w.row,kJungleOffset);
            for (int j=0;j<kSites;++j) {
                if (due[j]) {
                    due[j]+=h[kNextAbsoluteTick];
                    ++h[kWdlDueCount];
                }
                h[kJungleActiveCount]+=jungle[j]!=0;
            }
        }
        if (change==redistribute || change==supplement) {
            auto* e=field<std::int16_t>(w.row,kEnergyOffset);
            int total=0;
            for (int j : slots) total+=e[j];
            const int count=int(slots.size());
            for (int k=0;k<count;++k) {
                const int j=slots[k];
                assert(e[j]>0 && e[j]<=32767-30);
                e[j]=change==supplement ? e[j]+30 : total/count+(k<total%count);
            }
        }
    }
};

struct Snapshot {
    int alive{},negative{},eligible{},edges{},opposite{},ready{},willing{},total{},ages{},health{};
    int resources{},waste{},impact{},pending{},occupied_stock{},occupied_waste{},hazards{};
    std::vector<int> occupied;

    Snapshot(World& w,WorldRisk& risk) {
        auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
        auto* occ=field<std::uint16_t>(w.row,kOccupancyOffset);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            ++alive;
            negative+=sex(w,j);
            eligible+=energy[j]>=60;
            total+=energy[j];
            ages+=field<std::uint16_t>(w.row,kAgeOffset)[j];
            health+=field<std::int16_t>(w.row,kHealthOffset)[j];
            const int s=w.positions()[j];
            assert(occ[s]==j);
            hazards+=risk.bad(s,1800,384);
            bool neighbor=false;
            for (int dir : {1,2,3,4}) {
                const int k=occ[movement_target(s,dir)];
                if (k==kEmpty) continue;
                if (dir==2 || dir==3) ++edges;
                if (sex(w,j)==sex(w,k)) continue;
                if (dir==2 || dir==3) ++opposite;
                if (energy[j]<60 || energy[k]<60) continue;
                if (dir==2 || dir==3) ++ready;
                neighbor=true;
            }
            willing+=neighbor;
        }
        assert(unsigned(alive)==w.header()[kActiveCount]);
        if (!alive) return;
        for (int j=0;j<kSites;++j) {
            const int food=field<std::uint16_t>(w.row,kResourceOffset)[j];
            const int trash=field<std::uint16_t>(w.row,kWasteOffset)[j];
            resources+=food;
            waste+=trash;
            impact+=field<std::uint16_t>(w.row,kEedImpactOffset)[j];
            pending+=field<std::uint16_t>(w.row,kEedPendingOffset)[j];
            if (occ[j]!=kEmpty) {
                occupied.push_back(j);
                occupied_stock+=food;
                occupied_waste+=trash;
            }
        }
        assert(int(occupied.size())==alive);
    }
    void emit() const {
        for (auto v : {alive,negative,eligible,edges,opposite,ready,willing,total,ages,health,
                       resources,waste,impact,pending,occupied_stock,occupied_waste,hazards})
            std::cout << ',' << v;
    }
};
}
