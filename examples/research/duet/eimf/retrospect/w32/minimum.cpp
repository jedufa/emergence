// CPU proof search for the bounded W32 coordinate family. Input is prepared by
// minimum.py from a verified catalog. Only a complete traversal can certify a
// quotient. Every counterexample, including extrema samples, is replayed there.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using H = std::array<int, 6>;
using Score = std::array<int, 7>;
using Key = std::uint64_t;
using Mask = unsigned;
using Cues = std::array<std::array<int, 2>, 4>;

int read(int low = -10000000, int high = 10000000) {
    int v;
    if (!(std::cin >> v) || v < low || v > high) throw std::runtime_error("invalid proof input");
    return v;
}

int sign(int x) { return (x > 0) - (x < 0); }
int clip(int x) { return std::clamp(x, -1023, 1023); }
int price(int a, int bit) { return a == 5 * bit ? 84 : (a == 0 || a == 5) ? 12 : 48; }

struct Row {
    int bias{}, sense{};
    H w{};

    int sum(const H& h) const {
        int p = 0;
        for (int j = 0; j < 6; ++j) p += w[j] * h[j];
        return p;
    }
};

struct Network {
    int n = read(1, 6);
    std::array<Row, 6> rows{};
    std::array<Score, 6> votes{};
    Score base{};
    std::array<H, 4> starts{};
    Cues cues{};

    Network() {
        for (int i = 0; i < n; ++i) {
            rows[i].sense = read(-1, 1);
            for (int j = 0; j <= i; ++j) rows[i].w[j] = read(-1, 1);
        }
        for (int i = 0; i < n; ++i) for (int& v : votes[i]) v = read();
        for (int& v : base) v = read();
        for (auto& h : starts) for (int i = 0; i < n; ++i) h[i] = read(-1023, 1023);
        for (auto& c : cues) for (int& v : c) v = read(12, 84);
    }

    H step(const H& h, int x) const {
        H out{};
        for (int i = 0; i < n; ++i) {
            const Row& r = rows[i];
            out[i] = clip(r.bias + r.sense * x + r.sum(h));
        }
        return out;
    }

    int winner(const H& h) const {
        Score s = base;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 7; ++k) s[k] += sign(h[i]) * votes[i][k];
        return int(std::max_element(s.begin(), s.end()) - s.begin());
    }

    int feature(const H& h, int i) const {
        return i < n ? h[i] : rows[i - n].sum(h);
    }
};

// Signed values in the proof tables are little-endian 16-bit integers. Even a
// full six-term recurrent sum is within [-6138,6138].
void put(std::ostream& out, int x) {
    auto u = static_cast<std::uint16_t>(x);
    out.put(char(u & 255));
    out.put(char(u >> 8));
}

Key key(const H& h, Mask m) {
    Key k = 0;
    for (; m; m &= m-1) k = (k << 11) | unsigned(1023 + h[std::countr_zero(m)]);
    return k;
}

struct Hash {
    std::size_t operator()(const H& h) const {
        Key x = 0;
        for (int v : h) x = 2267 * x + unsigned(v + 1023);
        return x ^ (x >> 29);
    }
};

struct Node {
    H h;
    int parent, digit;
    std::array<int, 4> answer{};
    std::array<int, 8> next{};
};

struct Extremes { int lo, hi; };

struct Search {
    const Network& net;
    int cap;
    std::vector<Node> nodes;
    std::vector<Mask> covered;

    Search(const Network& n, int limit) : net(n), cap(limit) {}

    // For ordinary BFS, deduplicate on the entire raw state. A nonzero
    // context selects an extra lower-bound search. In that search only,
    // enqueue strict extrema of a candidate discarded row at the same key.
    bool explore(Mask context = 0, int dropped = 0) {
        std::unordered_map<H, int, Hash> seen;
        std::unordered_map<Key, Extremes> bounds;
        auto add = [&](H h, int previous, int digit) {
            int id = int(nodes.size());
            if (!context) {
                auto [it, fresh] = seen.emplace(h, id);
                if (!fresh) return it->second;
            } else {
                auto [it, fresh] = bounds.emplace(key(h, context), Extremes{id, id});
                if (!fresh) {
                    auto& b = it->second;
                    if (h[dropped] < nodes[b.lo].h[dropped]) b.lo = id;
                    else if (h[dropped] > nodes[b.hi].h[dropped]) b.hi = id;
                    else return -1;
                }
            }
            nodes.push_back(Node{h, previous, digit});
            return id;
        };
        for (int i = 0; i < 4; ++i) add(net.starts[i], -1, i);
        for (int i = 0; i < int(nodes.size()); ++i) {
            if (int(nodes.size()) > cap) {
                nodes.resize(i);  // Only fully evaluated states may supply witnesses.
                return false;
            }
            Node s = nodes[i];
            for (int c = 0; c < 4; ++c) {
                auto [x, y] = net.cues[c];
                H offered = net.step(net.step(s.h, x), y);
                int a = s.answer[c] = net.winner(offered);
                for (int b : {0, 1}) {
                    int digit = 2*c + b;
                    s.next[digit] = add(net.step(offered, price(a, b)), i, digit);
                }
            }
            nodes[i] = s;
        }
        return !context;
    }

    std::string path(int i) const {
        std::string word;
        for (; i >= 0; i = nodes[i].parent) word.push_back(char('0' + nodes[i].digit));
        return std::string(word.rbegin(), word.rend());
    }

    void witness(int a, int b) {
        Mask mask = 0;
        for (int i = 0; i < 2*net.n; ++i)
            if (net.feature(nodes[a].h, i) == net.feature(nodes[b].h, i)) mask |= 1u << i;
        int cue = 0;
        while (nodes[a].answer[cue] == nodes[b].answer[cue]) ++cue;
        if (!covered.empty()) std::cout << ',';
        std::cout << "[\"" << path(a) << "\",\"" << path(b) << "\",\"" << 2*cue << "\"]";
        covered.push_back(mask);
    }

    void pairs(bool complete, std::ostream& table) {
        std::cout << "{\"complete\":" << (complete ? "true" : "false")
                  << ",\"explored\":" << nodes.size() << ",\"witnesses\":[";
        for (int j = 1; j < 2*net.n; ++j) for (int i = 0; i < j; ++i) {
            Mask mask = (1u << i) | (1u << j);
            if (std::any_of(covered.begin(), covered.end(),
                            [mask](Mask m) { return (m & mask) == mask; })) continue;
            auto pair = [&](int id) {
                const H& h = nodes[id].h;
                return (net.feature(h, i) + 8192) * 16384 + net.feature(h, j) + 8192;
            };
            std::unordered_map<int, int> first;
            std::vector<int> representatives;
            bool valid = complete;
            for (int id = 0; id < int(nodes.size()); ++id) {
                auto [it, fresh] = first.emplace(pair(id), id);
                if (fresh) {
                    if (complete) representatives.push_back(id);
                    continue;
                }
                int other = it->second;
                if (nodes[id].answer != nodes[other].answer) {
                    witness(other, id);
                    valid = false;
                    break;
                }
                if (valid) for (int a = 0; a < 8; ++a) {
                    if (pair(nodes[id].next[a]) != pair(nodes[other].next[a])) valid = false;
                }
            }
            if (!valid) continue;
            auto write = [&](int id) {
                put(table, net.feature(nodes[id].h, i));
                put(table, net.feature(nodes[id].h, j));
            };
            for (int id : representatives) {
                write(id);
                for (int a : nodes[id].answer) table.put(char(a));
                for (int next : nodes[id].next) write(next);
            }
            std::cout << "],\"coordinates\":[" << i << ',' << j << "],\"keys\":"
                      << representatives.size() << "}\n";
            return;
        }
        std::cout << "]}\n";
    }
};

// Folded rows and sign lookup come from the pinned rank proof.
struct Folded {
    Network net;
    std::vector<int> direct;
    std::array<std::string, 4> decisions;

    explicit Folded(const Network& n) : net(n) {}

    void load() {
        int n = net.n;
        for (int i = 0; i < n; ++i) {
            Row& row = net.rows[i];
            row.bias = read(-6138, 6138);
            row.sense = read(-1, 1);
            for (int j = 0; j < n; ++j) {
                row.w[j] = read(-6, 6);
            }
        }
        int count = read(0, n), length = 1;
        for (int i = 0; i < count; ++i) {
            direct.push_back(read(0, n-1));
            length *= 3;
        }
        for (int c = 0; c < 4; ++c) {
            std::string& s = decisions[c];
            if (!(std::cin >> s) || int(s.size()) != length ||
                s.find_first_not_of(".0123456") != std::string::npos)
                throw std::runtime_error("invalid decision table");
        }
    }

    int winner(const H& h, int cue, int dropped = -1, int s = 0) const {
        int index = 0;
        for (int j : direct) index = 3*index + 1 + (j == dropped ? s : sign(h[j]));
        return decisions[cue][index] - '0';
    }
};

#include "shortcut.inc"

// An alternative upper proof drops a single row that cannot feed any kept
// row. The key may be smaller than the retained state, e.g. just the dropped
// row's ancestors. In that case require a unique sign and allow every price
// supported by the catalog sign table for the cue.
struct Cell {
    H h;
    int lo, hi;
    bool pending = false;
};

struct Closure : Folded {
    Mask active, context;
    int dropped, cap;
    std::array<std::vector<int>, 4> prices;
    std::vector<Cell> cells;
    std::unordered_map<Key, int> ids;
    std::deque<int> queue;

    Closure(const Network& n, int limit) : Folded(n), cap(limit) {
        active = read(1, (1 << n.n)-1);
        context = read(1, (1 << n.n)-1);
        dropped = read(0, n.n-1);
        Mask known = context | (1u << dropped);
        if ((known & active) != known || (context & (1u << dropped)) ||
            std::popcount(context) > 3) throw std::runtime_error("invalid context");
        load();
        for (int i = 0; i < n.n; ++i) {
            for (int j = 0; j < n.n; ++j) {
                if (!net.rows[i].w[j]) continue;
                if (((active >> i) & 1u) && (!((active >> j) & 1u) || (i != dropped && j == dropped)))
                    throw std::runtime_error("discarded dependency");
                if (((known >> i) & 1u) && !((known >> j) & 1u))
                    throw std::runtime_error("unclosed interval context");
            }
        }
        for (int c = 0; c < 4; ++c) {
            const auto& s = decisions[c];
            if (s.find_first_of("05") != std::string::npos) prices[c] = {12, 84};
            if (s.find_first_of("12346") != std::string::npos) prices[c].push_back(48);
            if (prices[c].empty()) throw std::runtime_error("empty decision table");
        }
    }

    void merge(const H& a, const H& b) {
        Key x = key(a, context);
        if (x != key(b, context)) throw std::runtime_error("nonunique successor");
        int lo = std::min(a[dropped], b[dropped]), hi = std::max(a[dropped], b[dropped]);
        auto [it, fresh] = ids.emplace(x, int(cells.size()));
        if (fresh) cells.push_back(Cell{a, lo, hi});
        Cell& r = cells[it->second];
        if (!fresh && r.lo <= lo && hi <= r.hi) return;
        r.lo = std::min(lo, r.lo);
        r.hi = std::max(hi, r.hi);
        if (!r.pending) queue.push_back(it->second);
        r.pending = true;
    }

    bool prove(std::ostream& table) {
        for (const H& h : net.starts) merge(h, h);
        int visits = 0;
        while (!queue.empty()) {
            if (++visits > 4*cap || int(cells.size()) > cap) return false;
            int id = queue.front();
            queue.pop_front();
            cells[id].pending = false;
            H a = cells[id].h, b = a;
            a[dropped] = cells[id].lo;
            b[dropped] = cells[id].hi;
            for (int c = 0; c < 4; ++c) {
                auto [x, y] = net.cues[c];
                // With identical parents a clipped affine function is monotone
                // in the dropped row (possibly decreasing). Endpoints suffice.
                H l = net.step(net.step(a, x), y), r = net.step(net.step(b, x), y);
                int lo = sign(std::min(l[dropped], r[dropped]));
                int hi = sign(std::max(l[dropped], r[dropped]));
                if ((context | (1u << dropped)) == active) {
                    int action = winner(l, c, dropped, lo);
                    if (action < 0) return false;
                    for (int s = lo+1; s <= hi; ++s) if (winner(l, c, dropped, s) != action) return false;
                    for (int bit : {0, 1}) {
                        int p = price(action, bit);
                        merge(net.step(l, p), net.step(r, p));
                    }
                } else {
                    if (lo != hi) return false;
                    for (int p : prices[c]) merge(net.step(l, p), net.step(r, p));
                }
            }
        }
        for (const Cell& r : cells) {
            for (Mask m = context; m; m &= m-1) put(table, r.h[std::countr_zero(m)]);
            put(table, r.lo);
            put(table, r.hi);
        }
        std::cout << "{\"keys\":" << cells.size() << ",\"visits\":" << visits << "}\n";
        return true;
    }
};
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("expected mode and output path");
    std::string mode(argv[1]);
    std::ofstream table;
    table.exceptions(std::ios::badbit | std::ios::failbit);
    int cap = read(1, 1000000);
    Network net;
    if (mode == "shortcut") {
        shortcut(net, cap, argv[2]);
        return 0;
    }
    table.open(argv[2], std::ios::binary);
    if (mode == "interval") {
        if (!Closure(net, cap).prove(table)) std::cout << "null\n";
    } else {
        Search s(net, cap);
        bool complete = false;
        if (mode == "graph") complete = s.explore();
        else if (mode == "extrema") {
            Mask context = read(1, (1 << net.n)-1);
            s.explore(context, read(0, net.n-1));
        } else throw std::runtime_error("unknown mode");
        s.pairs(complete, table);
    }
    table.close();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
