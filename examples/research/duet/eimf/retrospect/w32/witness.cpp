// Bounded search for pairs of attainable states that share coordinates
// yet give different answers to one common future. Python replays each pair.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using H = std::array<int, 6>;
using Score = std::array<int, 7>;

int read() {
    int v;
    if (!(std::cin >> v)) throw std::runtime_error("truncated witness input");
    return v;
}

struct Network {
    int n = read();
    H sense{};
    std::array<H, 6> recurrent{};
    std::array<Score, 6> vote{};
    Score base{};
    std::array<H, 4> starts{};
    std::array<std::array<int, 2>, 4> cues{};

    Network() {
        if (n < 1 || n > 6) throw std::runtime_error("width");
        for (int i = 0; i < n; ++i) {
            sense[i] = read();
            for (int j = 0; j <= i; ++j) recurrent[i][j] = read();
        }
        for (int i = 0; i < n; ++i) for (auto& v : vote[i]) v = read();
        for (auto& v : base) v = read();
        for (auto& h : starts) for (int i = 0; i < n; ++i) h[i] = read();
        for (auto& pair : cues) for (auto& x : pair) x = read();
    }

    int predictor(const H& h, int i) const {
        int p = 0;
        for (int j = 0; j <= i; ++j) p += recurrent[i][j] * h[j];
        return p;
    }

    H step(const H& h, int x) const {
        H result{};
        for (int i = 0; i < n; ++i)
            result[i] = std::clamp(predictor(h, i) + sense[i]*x, -1023, 1023);
        return result;
    }

    int offer(H& h, int code) const {
        for (int x : cues[code/2]) h = step(h, x);
        Score s = base;
        for (int i = 0; i < n; ++i) {
            int v = (h[i] > 0) - (h[i] < 0);
            for (int j = 0; j < 7; ++j) s[j] += v * vote[i][j];
        }
        int a = int(std::max_element(s.begin(), s.end()) - s.begin());
        h = step(h, a == 5*(code%2) ? 84 : (a == 0 || a == 5) ? 12 : 48);
        return a;
    }
};

struct Sample {
    H h;
    std::string path;
    std::array<int,12> features{};
    std::array<int,4> answers{};
};

// A fixed unsigned stream defines only search order. No likelihood claim.
int symbol(std::uint32_t& x) {
    x = x*1664525u + 1013904223u;
    return int(x >> 29);
}

struct Search {
    const Network& net;
    std::vector<Sample> samples;
    std::vector<int> masks;

    explicit Search(const Network& a) : net(a) {
        std::map<H, int> seen;
        auto add = [&](H h, const std::string& path) {
            if (!seen.emplace(h, 1).second) return;
            Sample s{h, path};
            for (int i = 0; i < net.n; ++i) {
                s.features[i] = h[i];
                s.features[i + net.n] = net.predictor(h, i);
            }
            for (int i = 0; i < 4; ++i) {
                H k = h;
                s.answers[i] = net.offer(k, 2*i);
            }
            samples.push_back(s);
        };
        for (int i = 0; i < 4; ++i) add(net.starts[i], std::to_string(i));
        for (std::size_t i = 0; i < samples.size() && samples[i].path.size() <= 3; ++i) {
            for (int j = 0; j < 8; ++j) {
                H h = samples[i].h;
                net.offer(h, j);
                add(h, samples[i].path + char('0' + j));
            }
        }
        std::uint32_t stream = 42;
        for (int i = 0; i < 128; ++i) {
            H h = net.starts[i%4];
            std::string path = std::to_string(i%4);
            for (int j = 0; j < 128; ++j) {
                int x = symbol(stream);
                net.offer(h, x);
                path += char('0' + x);
                add(h, path);
            }
        }
    }

    void emit(const Sample& l, const Sample& r, const std::string& suffix) {
        int matched = 0;
        for (int i = 0; i < 2*net.n; ++i)
            if (l.features[i] == r.features[i]) matched |= 1 << i;
        if (!masks.empty()) std::cout << ',';
        std::cout << "[\"" << l.path << "\",\"" << r.path << "\",\"" << suffix << "\"]";
        masks.push_back(matched);
    }

    bool refute(int mask) {
        for (int m : masks) if ((m & mask) == mask) return true;
        std::unordered_map<std::uint64_t, const Sample*> first;
        std::vector<std::pair<const Sample*, const Sample*>> pairs;
        for (auto& s : samples) {
            std::uint64_t key = 0;
            for (int m = mask; m; m &= m - 1) {
                // All row sums fit signed 14 bits. At most three coordinates.
                key = (key << 14) | unsigned(s.features[std::countr_zero(unsigned(m))] + 8192);
            }
            auto [it, fresh] = first.emplace(key, &s);
            if (fresh) continue;
            const auto& t = *it->second;
            for (int i = 0; i < 4; ++i) if (s.answers[i] != t.answers[i]) {
                emit(t, s, std::to_string(2*i));
                return true;
            }
            pairs.emplace_back(&t, &s);
        }
        if (pairs.empty()) return false;
        std::uint32_t stream = 17;
        for (int i = 0; i < 1024; ++i) {
            auto [a, b] = pairs[symbol_index(stream, pairs.size())];
            H l = a->h, r = b->h;
            std::string path;
            for (int j = 0; j < 128 && l != r; ++j) {
                int x = symbol(stream);
                path += char('0' + x);
                if (net.offer(l, x) != net.offer(r, x)) {
                    emit(*a, *b, path);
                    return true;
                }
            }
        }
        return false;
    }

    static std::size_t symbol_index(std::uint32_t& stream, std::size_t size) {
        symbol(stream);
        return (std::uint64_t(stream)*size) >> 32;
    }

    void run(int dimension) {
        for (int k = 0; k < dimension; ++k) {
            for (int mask = 0; mask < (1 << (2*net.n)); ++mask)
                if (std::popcount(unsigned(mask)) == k && !refute(mask)) return;
        }
    }
};
struct Edges {
    std::array<int, 4> answer{};
    std::array<int, 8> next{};
    bool operator==(const Edges&) const = default;
};

// Optional exact fallback after interval over-approximation and bounded
// witness search both fail to decide whether this predictor suffices.
void closure(const Network& net, int coordinate) {
    if (coordinate < 0 || coordinate >= net.n) throw std::runtime_error("row");
    std::map<int, Edges> quotient;
    std::map<H, int> seen;
    std::vector<H> queue;
    auto add = [&](H h) {
        if (seen.emplace(h, 1).second) queue.push_back(h);
    };
    for (auto h : net.starts) add(h);
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (queue.size() > 250000) {
            std::cout << "null\n";
            return;
        }
        H h = queue[i];
        Edges e;
        for (int j = 0; j < 8; ++j) {
            H v = h;
            e.answer[j/2] = net.offer(v, j);
            e.next[j] = net.predictor(v, coordinate);
            add(v);
        }
        auto [p, fresh] = quotient.emplace(net.predictor(h, coordinate), e);
        if (!fresh && p->second != e) {
            std::cout << "null\n";
            return;
        }
    }
    std::cout << "[" << queue.size();
    for (const auto& [z, e] : quotient) {
        std::cout << ",[" << z << ",\"";
        for (int a : e.answer) std::cout << a;
        std::cout << '"';
        for (int q : e.next) std::cout << ',' << q;
        std::cout << ']';
    }
    std::cout << "]\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--closure") {
        int row;
        while (std::cin >> row) closure(Network{}, row);
        return std::cin.eof() ? 0 : 1;
    }
    int d;
    while (std::cin >> d) {
        if (d < 1 || d > 4) throw std::runtime_error("dimension");
        Network n;
        std::cout << '[';
        if (d > 0) Search(n).run(d);
        std::cout << "]\n";
    }
    return std::cin.eof() ? 0 : 1;
}
