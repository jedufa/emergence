// Exhaustive physical-address screen. No mutation RNG, policy, or world updates.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <vector>

namespace {
using Values = std::array<int, 6>;
using Motor = std::array<int, 7>;
constexpr int length(int n) { return n * (n + 9); }
constexpr int sign(int x) { return (x > 0) - (x < 0); }

struct Genotype {
    int width[2]{};
    int strand[2][length(6)]{};
    int n() const { return std::max(width[0], width[1]); }
    int get(int k) const { return strand[0][k] + strand[1][k]; }

    Values step(const Values& last, int x) const {
        Values now{};
        for (int i = 0; i < n(); ++i) {
            int v = x * sign(get(length(i)));
            for (int j = 0; j < i; ++j)
                v += last[j] * sign(get(length(i) + 9 + 2 * j));
            now[i] = std::clamp(v, -1023, 1023);
        }
        return now;
    }

    Values replay(const Values& history, int available = 6) const {
        Values h{};
        for (int k = available - 1; k >= 0; --k) h = step(h, history[k]);
        return h;
    }

    Motor scores(const Values& h) const {
        Motor v{};
        for (int i = 0; i < n(); ++i)
            for (int k = 0; k < 7; ++k)
                v[k] += 96 * sign(h[i]) * get(length(i) + 2 + k);
        return v;
    }

    // Reconstruct oriented impulse responses independently from both strands.
    // The small unit impulse cannot reach 1023 in six ordered positions.
    std::array<int, 3> labels() const {
        std::array<Values, 6> response{};
        Values h{};
        for (int t = 0; t < 6; ++t) {
            h = step(h, t == 0);
            for (int i = 0; i < n(); ++i)
                response[i][t] = h[i] * sign(get(length(i) + 2) - get(length(i) + 7));
        }
        std::array<int, 3> masks{};
        for (int i = 0; i < n(); ++i) {
            if (response[i] == Values{-1, 0, 1}) masks[0] |= 1 << i;
            if (response[i] == Values{-1, 1}) masks[1] |= 1 << i;
            if (response[i] == Values{1, -1}) masks[2] |= 1 << i;
        }
        return masks;
    }
};

std::vector<Values> probes() {
    std::vector<Values> out;
    constexpr int grid[] = {1, 26, 30, 34, 1023};
    for (int a : grid) for (int b : grid) for (int c : grid)
        out.push_back({a, b, c, b, b, b});
    constexpr int pairs[][2] = {{1,1023}, {1023,1}, {1023,1023}, {30,30},
                                {26,34}, {34,26}, {1,1}, {1023,30}};
    for (auto [x,y] : pairs) out.push_back({x,y,x,y,x,y});
    assert(out.size() == 133);
    return out;
}

struct Address {
    int side, k, delta;
    void change(Genotype& g, int direction) const {
        int& v = g.strand[side][k];
        v += direction * delta;
        assert(-3 <= v && v <= 3);
    }
};
struct Counts {
    long tried{}, matched{}, residual{};
    int peak{}, longest{};
};

void scan(int uid, Genotype g, bool joint) {
    const auto histories = probes();
    std::vector<Motor> target;
    for (auto h : histories) {
        Values check{};
        Motor expected{};
        for (auto& x : check) std::cin >> x;
        for (auto& x : expected) std::cin >> x;
        assert(std::cin && h == check);
        Values v = g.replay(h);
        h[0] = h[1];
        v[2] = g.replay(h)[2];
        if (joint) v[1] = -v[1];
        target.push_back(g.scores(v));
        assert(target.back() == expected);
    }

    // Slots 0..11 count singles by homolog and distance. Slots 12..15 count
    // AA, AB at the same local address, AB elsewhere, and BB respectively.
    std::array<Counts, 16> counts{};
    auto test = [&](int group, Address a, Address b = {-1,-1,0}) {
        auto& stats = counts[group];
        ++stats.tried;
        a.change(g, 1);
        if (b.side >= 0) b.change(g, 1);
        int passed = 0;
        for (const auto& h : histories) {
            const Motor scores = g.scores(g.replay(h));
            if (scores != target[passed]) {
                // All seven errors at the first distinguishing history.
                for (int k = 0; k < 7; ++k) {
                    const int error = std::abs(scores[k] - target[passed][k]);
                    stats.residual += error;
                    stats.peak = std::max(stats.peak, error);
                }
                break;
            }
            ++passed;
        }
        if (passed == int(histories.size())) {
            ++stats.matched;
            std::cout << "match " << uid << ' ' << group << ' ' << a.side << ' '
                      << a.k << ' ' << a.delta << ' ' << b.side << ' ' << b.k
                      << ' ' << b.delta << '\n';
        }
        stats.longest = std::max(stats.longest, passed);
        if (b.side >= 0) b.change(g, -1);
        a.change(g, -1);
    };

    std::vector<Address> steps;
    for (int s : {0, 1}) for (int k = 0; k < length(g.width[s]); ++k) {
        const int before = g.strand[s][k];
        for (int x = -3; x <= 3; ++x) if (x != before) {
            Address a{s, k, x - before};
            test(6*s + std::abs(a.delta) - 1, a);
            if (std::abs(a.delta) == 1) steps.push_back(a);
            assert(g.strand[s][k] == before);
        }
    }
    for (auto i = steps.begin(); i != steps.end(); ++i)
        for (auto j = i + 1; j != steps.end(); ++j) {
            if (i->side == j->side && i->k == j->k) continue;
            const int group = i->side == j->side ? (i->side ? 15 : 12)
                             : (i->k == j->k ? 13 : 14);
            test(group, *i, *j);
        }
    for (int k = 0; k < 16; ++k) {
        const auto& x = counts[k];
        std::cout << "class " << uid << ' ' << k << ' ' << x.tried << ' '
                  << x.matched << ' ' << x.residual << ' ' << x.peak << ' '
                  << x.longest << '\n';
    }
}
}

int main() {
    for (int j = 0; j < 512; ++j) {
        int uid, age;
        Genotype g{};
        std::cin >> uid >> age;
        assert(age >= 0 && age <= 511);
        for (int s : {0, 1}) {
            std::cin >> g.width[s];
            assert(0 <= g.width[s] && g.width[s] <= 6);
            for (int k = 0; k < length(g.width[s]); ++k) {
                std::cin >> g.strand[s][k];
                assert(std::abs(g.strand[s][k]) <= 3);
            }
        }
        Values history{}, recorded{};
        for (int k = 0; k < std::min(age, 6); ++k) std::cin >> history[k];
        for (int i = 0; i < g.n(); ++i) std::cin >> recorded[i];
        std::array<int, 3> masks{};
        for (auto& mask : masks) std::cin >> mask;
        assert(std::cin && g.replay(history, std::min(age, 6)) == recorded && g.labels() == masks);
        if (!masks[0]) continue;
        assert(masks[0] == 4 && (masks[1] == 2 || !masks[1]) && !masks[2]);
        scan(uid, g, masks[1] == 2);
    }
    std::cin >> std::ws;
    return std::cin.eof() && std::cout.flush() ? 0 : 1;
}
