// A conservative transport step outside the W32 kernel. No agent inputs,
// actions, food fields or reward functions change.
#pragma once
#include "../flux.hpp"

namespace {
namespace ecology {
using namespace duet;

// Change founder positions only. Sort by original random placement to
// preserve the same ordering across shapes, then translate on the torus.
enum Layout { scattered, compact, pairs, squares, lines, grid, shuffled };
void arrange(State& s, Layout layout, unsigned placement_seed = 0) {
    if (layout == scattered) return;
    auto& w = s.w;
    assert(s.live() == kInitialPopulation && w.header()[kNextAbsoluteTick] == 0);
    auto* occupancy = field<std::uint16_t>(w.row, kOccupancyOffset);
    std::array<int, kInitialPopulation> slots{};
    std::iota(slots.begin(), slots.end(), 0);
    auto* pos = w.positions();
    std::sort(slots.begin(), slots.end(), [pos](int a, int b) { return pos[a] < pos[b]; });
    std::fill_n(occupancy, kSites, kEmpty);
    // Placebo draws use precisely the W32 study shuffle and slot assignment
    // with an alternative initial placement stream. No world RNG keys change.
    if (layout == shuffled) {
        std::mt19937 placement(placement_seed);
        std::array<int, kSites> order{};
        std::iota(order.begin(), order.end(), 0);
        for (int j = kSites-1; j > 0; --j) std::swap(order[j], order[placement() % (j+1)]);
        for (int j = 0; j < kInitialPopulation; ++j) {
            pos[j] = order[j];
            occupancy[order[j]] = j;
        }
        return;
    }
    const int origin = int(w.header()[kRngKey] % kSites);
    for (int i = 0; i < kInitialPopulation; ++i) {
        int x = 0, y = 0;
        switch (layout) {
            case compact: x = i%16; y = i/16; break;
            case pairs: x = 4*((i/2)%8) + i%2; y = 2*(i/16); break;
            case squares: x = 4*((i/4)%8) + i%2; y = 4*(i/32) + (i/2)%2; break;
            case lines: x = i%32; y = 4*(i/32); break;
            case grid: x = 2*(i%16); y = 2*(i/16); break;
            default: std::abort();
        }
        const int site = (x + origin%32)%32 + 32*((y + origin/32)%32);
        const int slot = slots[i];
        assert(w.alive(slot) && occupancy[site] == kEmpty);
        pos[slot] = site;
        occupancy[site] = slot;
    }
}

struct Budget {
    long flux{}, native{}, vacant{}, extra{}, waste{}, food{}, potential{}, impact_loss{};
    long growth_loss{}, cap_loss{}, marginal{}, exposure{}, constrained{}, empty{}, harvest{};
    long food_initial{};

    explicit Budget(State& s) {
        const auto* stock = field<std::uint16_t>(s.w.row, kResourceOffset);
        const auto* trash = field<std::uint16_t>(s.w.row, kWasteOffset);
        for (int i = 0; i < kSites; ++i) {
            food_initial += stock[i];
            assert(trash[i] == 0);
        }
        food = food_initial;
    }

    void step(State& s, const Trial& q, int divisor) {
        assert(q.ticks == 1 && q.freeze && (q.cleanup == 0 || q.cleanup == 1));
        assert(!divisor || !q.cleanup);
        auto& w = s.w;
        auto* trash = field<std::uint16_t>(w.row, kWasteOffset);
        auto* stock = field<std::uint16_t>(w.row, kResourceOffset);
        auto* impact = field<std::uint16_t>(w.row, kEedImpactOffset);
        auto* pending = field<std::uint16_t>(w.row, kEedPendingOffset);
        auto* terrain = field<std::uint8_t>(w.row, kTerrainOffset);
        auto* occupied = field<std::uint16_t>(w.row, kOccupancyOffset);
        const auto key = rng_tick_key(w.header(), w.header()[kNextAbsoluteTick]);
        if (divisor) flux += diffuse(trash, divisor);

        // Independent, integer reconstruction of every site's native resource
        // equation. This observes the field without changing the engine row.
        int before_harvest[kSites], after_decay[kSites];
        for (int i = 0; i < kSites; ++i) {
            const int first = trash[i] - (q.cleanup && trash[i] > 0);
            extra += trash[i] - first;
            native += first > 0;
            vacant += first > 0 && occupied[i] == kEmpty;
            const int residue = after_decay[i] = std::max(0, first - 1);
            const auto r = counter_rng4x32(key, kDomainSiteEnvironment, i, 0, 0);
            const int damage = std::min(4095, int(impact[i]) + pending[i]);
            const int loss = damage ? std::min(int(stock[i]), std::max(1, damage / 32)) : 0;
            const int growth = 1 + int(r.y % 4) + (terrain[i] == 0);
            const int cap = 96 + int(r.x % 64) - 8 * terrain[i];
            const int clean = int(stock[i]) - loss + growth;
            const int blocked = std::min(growth, residue / 32);
            const int ready = before_harvest[i] = std::min(cap, clean - blocked);
            const int local_cost = std::min(cap, clean) - ready;
            potential += growth;
            impact_loss += loss;
            growth_loss += blocked;
            cap_loss += clean - blocked - ready;
            marginal += local_cost;
            if (occupied[i] != kEmpty) {
                exposure += residue;
                constrained += local_cost > 0;
                empty += ready == 0;
            }
        }
        s.advance(q);
        waste = food = 0;
        for (int i = 0; i < kSites; ++i) {
            const int uptake = before_harvest[i] - stock[i];
            assert(0 <= uptake && uptake <= 7);
            assert(pending[i] == uptake);
            // One unit per site occupied after movement, before death or birth.
            const int deposit = int(trash[i]) - after_decay[i] - uptake;
            assert((deposit == 0 || deposit == 1) && (deposit || !uptake));
            harvest += uptake;
            waste += trash[i];
            food += stock[i];
        }
        assert(harvest == s.m.earned + s.m.lost);
        // No saturation at the waste cap is allowed to hide a loss.
        assert(waste == s.m.decisions + harvest - native - extra);
        assert(food == food_initial + potential - impact_loss - growth_loss - cap_loss - harvest);
    }
    void emit() const {
        std::cout << ',' << flux << ',' << native << ',' << vacant << ',' << extra
                  << ',' << waste << ',' << food << ',' << food_initial << ',' << potential
                  << ',' << impact_loss << ',' << growth_loss << ',' << cap_loss << ',' << marginal
                  << ',' << exposure << ',' << constrained << ',' << empty << ',' << harvest;
    }
};
}  // namespace ecology
}  // namespace
