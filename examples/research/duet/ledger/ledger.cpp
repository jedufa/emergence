// Read-only accounting around the W32 serial transition. No cue stream or circuit.
#include "../../w32_study.hpp"
#include <iostream>
#include <string>
#ifdef NDEBUG
#error The energy ledger requires assertions
#endif

namespace {
constexpr int fee = 30;
struct Life {
    int slot = -1;
    int born = -1;  // Founders never contribute to the breeding-child count.
    int depth = 0;
    int payments = 0;
};
struct Before {
    std::uint64_t id;
    int energy, health, age, site;
    bool paid;
};

struct Ledger {
    World world;
    unsigned seed;
    std::string start;
    int minimum, credit;
    std::vector<Life> lives;
    long energy{}, initial{}, lost{}, rests{}, uptake{}, births{}, deaths{}, zero_alive{};
    long exhausted{}, aged{}, health_loss{}, reused{}, reused_zero{}, reuse_loss{};
    long founder_payments{}, breeders{}, twice{}, depth{}, late_births{}, late_breeders{};
    long window_births{}, window_breeders{};

    Ledger(unsigned seed, const std::string& start, int threshold, int grant)
        : world(seed), seed(seed), start(start), minimum(threshold), credit(grant),
          lives(kInitialPopulation + 1) {
        assert(start == "native" || start == "60");
        assert(minimum >= fee && (credit == 60 || credit == 80));
        for (int j = 0; j < kCapacity; ++j) if (world.alive(j)) {
            for (int h : {0, 1})
                field<std::int8_t>(world.row, kPolicyAllelesOffset)[policy_allele_index(h, 5, j)] = -22;
            express_genome(world.row, j);
            auto& e = field<std::int16_t>(world.row, kEnergyOffset)[j];
            if (start == "60") e = 60;
            initial += e;
            lives.at(world.ids()[j]).slot = j;
        }
        energy = initial;
    }

    void step(int tick, int window_start) {
        World& w = world;
        const auto* header = w.header();
        const auto* powers = field<std::int16_t>(w.row, kEnergyOffset);
        const auto* health = field<std::int16_t>(w.row, kHealthOffset);
        const auto* age = field<std::uint16_t>(w.row, kAgeOffset);
        assert(header[kNextAbsoluteTick] == unsigned(tick) && header[kNextAgentId] == lives.size());
        std::array<Before, kCapacity> old{};
        long before = 0;
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            old[j] = {w.ids()[j], powers[j], health[j], age[j], w.positions()[j], false};
            assert(lives.at(old[j].id).slot == j && old[j].id && powers[j] >= 0);
            before += powers[j];
        }
        assert(before == energy);
        int actions[kCapacity], intake[kCapacity];
        std::fill_n(actions, kCapacity, -1);
        std::uint64_t rules = kFullCapabilityMask & ~kMutation;
        if (credit == 60) rules |= kBalancedTransfer;
        advance_reference_kernel(w.row, kStateBytes, w.scratch, sizeof(w.scratch),
            w.events, kEventRowsPerTick, &w.count, 1, rules, minimum, nullptr,
            nullptr, actions, nullptr, intake);
        assert(header[kStatus] == 0 && !header[kMutationCount]);
        assert(header[kNextAbsoluteTick] == unsigned(tick + 1));

        // Death precedes reproduction. A child can immediately reuse the slot,
        // so neither the post-step slot ID nor its energy identifies the loss.
        long removed = 0, died = 0, born = 0;
        for (int j = 0; j < kCapacity; ++j) {
            const auto& d = w.events[j];
            const auto& v = old[j];
            uptake += std::abs(intake[j]);
            rests += actions[j] == 0;
            assert(intake[j] == 0 && actions[j] == (v.id ? 0 : -1));
            if (!v.id) { assert(!d.event_kind); continue; }
            // W32 sets all inherited resistance and lifespan loci to zero.
            // No movement or attack occurs. WDL and jungle reflect this tick.
            int damage = field<std::uint8_t>(w.row, kWdlActiveOffset)[v.site]
                       + (field<std::uint8_t>(w.row, kJungleOffset)[v.site] > 24);
            bool died_now = v.energy == 0 || v.age + 1 > 384 || v.health <= damage;
            assert(d.event_kind == (died_now ? 1 : 0));
            if (!died_now) {
                assert(w.alive(j) && w.ids()[j] == v.id && w.positions()[j] == v.site);
                assert(health[j] == v.health - damage && age[j] == v.age + 1);
                continue;
            }
            assert(d.agent_id == v.id && d.absolute_tick == unsigned(tick) && d.site_index == v.site);
            ++died;
            removed += v.energy;
            if (v.energy == 0) ++exhausted;
            else if (v.age + 1 > 384) ++aged;
            else ++health_loss;
            if (w.alive(j)) {
                ++reused;
                reused_zero += !v.energy;
                reuse_loss += v.energy;
                assert(w.events[kCapacity + j].event_kind == 2 && w.ids()[j] != v.id);
            }
        }
        const auto first = lives.size();
        lives.resize(header[kNextAgentId]);
        for (int j = 0; j < kCapacity; ++j) {
            const auto& e = w.events[kCapacity + j];
            if (!e.event_kind) continue;
            assert(e.event_kind == 2 && e.absolute_tick == unsigned(tick));
            assert(w.alive(j) && e.agent_id == w.ids()[j] && e.agent_id >= first);
            assert(powers[j] == credit && !age[j] && health[j] == 100);
            auto& child = lives.at(e.agent_id);
            assert(child.slot == -1);
            child.slot = j;
            child.born = tick;
            ++born;
            ++window_births;
            late_births += tick >= 1024;
            for (auto uid : {e.parent_a_id, e.parent_b_id}) {
                assert(uid && uid < first);
                auto& parent = lives.at(uid);
                auto& p = old.at(parent.slot);
                assert(p.id == uid && w.alive(parent.slot) && w.ids()[parent.slot] == uid);
                assert(!p.paid && p.energy >= minimum);
                p.paid = true;
                child.depth = std::max(child.depth, parent.depth + 1);
                ++parent.payments;
                if (parent.born < 0) { ++founder_payments; continue; }
                assert(parent.born < tick && parent.payments <= 2);
                if (parent.payments == 1) {
                    ++breeders;
                    window_breeders += parent.born >= window_start;
                    late_breeders += parent.born >= 1024;
                } else ++twice;
            }
            depth = std::max(depth, long(child.depth));
        }

        long after = 0, alive = 0;
        zero_alive = 0;
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            ++alive;
            if (w.ids()[j] < first) {
                assert(old[j].id == w.ids()[j]);
                assert(powers[j] == old[j].energy - fee * old[j].paid);
            } else assert(w.events[kCapacity + j].event_kind == 2);
            assert(powers[j] >= 0);
            zero_alive += powers[j] == 0;
            after += powers[j];
        }
        births += born;
        deaths += died;
        lost += removed;
        energy = after;
        assert(after == before - removed + (credit - 2*fee) * born);
        assert(after == initial - lost + (credit - 2*fee) * births);
        assert(founder_payments + breeders + twice == 2*births);
        assert(lives.size() == first + born && w.count == born + died);
        assert(alive == kInitialPopulation + births - deaths);
        assert(header[kActiveCount] == unsigned(alive) && header[kBirthCount] == unsigned(births)
               && header[kDeathCount] == unsigned(deaths));
    }

    void run() {
        int tick = 0, start_tick = 0;
        for (int stop : {200, 512, 1024, 1800, 3600}) {
            window_births = window_breeders = 0;
            while (tick < stop && world.header()[kActiveCount]) {
                step(tick, start_tick);
                ++tick;
            }
            const auto alive = world.header()[kActiveCount];
            std::cout << seed << ',' << start << ',' << minimum << ',' << credit << ',' << stop
                      << ',' << tick << ',' << alive << ',' << zero_alive << ',' << initial
                      << ',' << energy << ',' << lost << ',' << births * credit << ',' << births * 2*fee
                      << ',' << births * (credit - 2*fee) << ',' << rests << ',' << uptake
                      << ',' << births << ',' << founder_payments << ',' << breeders << ',' << twice
                      << ',' << late_births << ',' << late_breeders
                      << ',' << window_births << ',' << window_breeders << ',' << depth
                      << ',' << deaths << ',' << exhausted << ',' << aged << ',' << health_loss
                      << ',' << reused << ',' << reused_zero << ',' << reuse_loss << '\n';
            start_tick = stop;
        }
    }
};
}  // namespace

int main() {
    unsigned seed;
    std::string start;
    int minimum, credit;
    while (std::cin >> seed >> start >> minimum >> credit)
        Ledger(seed, start, minimum, credit).run();
    return std::cout.flush() ? 0 : 1;
}
