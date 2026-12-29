// Finite-life probability calculation. No generator, mutation or selection here.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Event { int row, change; double weight; };
struct Delay { int row, cost, attempts; };
using Table = std::array<int, 56>;

Table decode(const std::string& code) {
    assert(code.size() == 56);
    Table t{};
    for (int i = 0; i < 56; ++i) {
        t[i] = code[i] - '0';
        assert(t[i] >= 0 && t[i] < 8);
    }
    return t;
}

void solve(const Table& t, int offers, int initial, bool after) {
    assert(offers >= 1 && offers <= 192 && initial >= 1 && initial <= 64);
    // Each block identifies a private row and hidden sign, with the sign
    // in the bottom bit. Energy indexes a position within the block.
    const int width = initial + 9 * offers + 1;
    std::array<std::vector<Event>, 16> arcs;
    std::array<std::array<Delay, 6>, 16> gaps{};
    for (int block = 0; block < 16; ++block) {
        const int row = block / 2, sign = block % 2;
        for (int cue : {0, 2}) {
            const int pos = 8 + 6*row + 2*cue;
            const int miss = 2*t[pos] + sign;
            if (!(t[row] & (1 << cue))) {
                arcs[block].push_back({miss, -1, 0.5});
            } else {
                const int gain = 2*t[pos+1] + sign;
                const double pay = (cue == 2*sign ? 7 : 1) / 16.0;
                arcs[block].push_back({miss, -10, 0.5 - pay});
                arcs[block].push_back({gain, 9, pay});
            }
        }
        // Blank transitions cannot receive a positive observation.
        // Precompute each physical step, even for a nonselective table.
        int z = row, cost = 0, attempts = 0;
        gaps[block][0] = {block, 0, 0};
        for (int d = 1; d <= 5; ++d) {
            const bool eat = (t[z] & 2) != 0;
            cost += eat ? 10 : 1;
            attempts += eat;
            z = t[10 + 6*z];
            gaps[block][d] = {2*z + sign, cost, attempts};
        }
    }

    std::vector<double> ready(16*width), served(16*width);
    ready[initial] = ready[width + initial] = 0.5;
    long double spent_ticks = 0, income = 0, attempts = 0;
    long double dead = 0, overshoot = 0, alive = 0, carried = 0;
    for (int age = 1; age <= offers; ++age) {
        const int limit = initial + 9*(age-1);
        std::fill(served.begin(), served.end(), 0.0);
        for (int block = 0; block < 16; ++block) {
            const double* from = ready.data() + block*width;
            for (const Event& ev : arcs[block]) {
                double* to = served.data() + ev.row*width;
                double total = 0;
                for (int e = 1; e <= limit; ++e) {
                    const double w = from[e]*ev.weight;
                    if (!w) continue;
                    total += w;
                    const int end = e + ev.change;
                    if (end > 0) to[end] += w;
                    else {
                        dead += w;
                        overshoot -= end*w;
                    }
                }
                spent_ticks += total;
                income += ev.change*total;
            }
        }

        alive = carried = 0;
        for (int block = 0; block < 16; ++block) {
            const double* from = served.data() + block*width;
            double n = 0, value = 0;
            for (int e = 1; e <= limit+9; ++e) {
                n += from[e];
                value += from[e]*e;
            }
            alive += n;
            carried += value;
        }
        assert(std::abs(alive+dead-1) < 1e-9L);
        assert(std::abs(carried-overshoot-initial-income) < 1e-7L);
        if (age == offers) break;
        std::fill(ready.begin(), ready.end(), 0.0);

        for (int block = 0; block < 16; ++block) {
            const double* from = served.data() + block*width;
            std::array<double, 6> survived{};
            for (int e = 1; e <= limit+9; ++e) {
                if (!from[e]) continue;
                for (int d = 0; d <= 5; ++d) {
                    const auto& g = gaps[block][d];
                    const int end = e - g.cost;
                    if (end <= 0) {
                        // This tick is lethal. All schedules of length d
                        // or longer have the same truncated trajectory.
                        const double w = from[e]*(6-d)/25;
                        dead += w;
                        overshoot -= w*end;
                        spent_ticks += w*d;
                        income -= w*g.cost;
                        attempts += w*g.attempts;
                        break;
                    }
                    const double w = from[e]*(d == 0 ? 20 : 1)/25;
                    const double hazard = after ? (d ? 5.0/32 : 0) : (d ? 0 : 5.0/128);
                    survived[d] += w;
                    ready[g.row*width + end] += w*(1-hazard);
                    if (hazard) ready[(g.row ^ 1)*width + end] += w*hazard;
                }
            }
            for (int d = 1; d <= 5; ++d) {
                spent_ticks += survived[d]*d;
                income -= survived[d]*gaps[block][d].cost;
                attempts += survived[d]*gaps[block][d].attempts;
            }
        }
    }
    std::cout << ' ' << alive << ' ' << carried-overshoot-initial << ' '
              << spent_ticks << ' ' << overshoot << ' ' << attempts;
}

int main() {
    std::cout << std::setprecision(17);
    std::string code;
    int offers, initial;
    while (std::cin >> code >> offers >> initial) {
        for (bool after : {false, true}) solve(decode(code), offers, initial, after);
        std::cout << '\n';
    }
    return std::cin.eof() && std::cout.flush() ? 0 : 1;
}
