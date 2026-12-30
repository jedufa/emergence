// Historical scan of the four-row slow-change study. Included after the pinned
// observer in a private copy. Nothing here participates in a live choice.
#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>

namespace census {
void check(bool value) {
    if (!value) throw std::runtime_error("historical census integrity failure");
}

// Reachable states of the controller composed with the free offer grammar.
// 2*s means row s at birth or just after a blank (no blank allowed now).
// 2*s+1 is the same row after a signed offer. Only one of these two states
// permits a blank, so they cannot merge in this grammar.
std::string canonical(Word g) {
    using Row = std::array<unsigned char, 5>;
    constexpr int offset[] = {0, 0, 2, 2, 1};   // A a b B .
    constexpr int profitable[] = {1, 0, 0, 1, 0};
    std::array<Row, 8> graph;
    int queue[8] = {}, index[8] = {0,-1,-1,-1,-1,-1,-1,-1}, size = 1;
    for (int i = 0; i < size; ++i) {
        const int node = queue[i];
        for (int k = 0; k < 5; ++k) {
            if (k == 4 && !(node & 1)) {
                graph[i][k] = 255;
                continue;
            }
            const int bit = 3*(node/2) + offset[k];
            const int eat = (g >> bit) & 1;
            const int row = (g >> (12 + 4*bit + 2*(eat && profitable[k]))) & 3;
            const int dest = 2*row + (k != 4);
            if (index[dest] < 0) {
                index[dest] = size;
                queue[size++] = dest;
            }
            graph[i][k] = 2*index[dest] + eat;
        }
    }
    // Output and successor-class signatures refine until stable. Label each
    // class by first occurrence in alphabet-ordered breadth-first traversal.
    std::array<int, 8> labels{};
    for (int round = 0; round <= size; ++round) {
        std::array<int, 8> next{};
        std::array<Row, 8> groups;
        int n = 0;
        for (int i = 0; i < size; ++i) {
            Row row = graph[i];
            for (auto& edge : row)
                if (edge != 255) edge = 2*labels[edge/2] + (edge & 1);
            int k = 0;
            while (k < n && groups[k] != row) ++k;
            if (k == n) groups[n++] = row;
            next[i] = k;
        }
        if (labels == next) {
            std::string bytes;
            bytes.reserve(n*5);
            for (int i = 0; i < n; ++i)
                bytes.append(reinterpret_cast<const char*>(groups[i].data()), 5);
            return bytes;
        }
        labels = next;
    }
    throw std::runtime_error("partition did not stabilize");
}

struct Rule {
    Word word;
    int members=0, gains=0, terminal=0, retained=0, kin_only=0;
    int zero=0, read=0, changed=0, founders=0;
    int first=0, tick=0, flags=0;
};

void put(Word v, int bytes=4) {
    for (int i=0; i<bytes; ++i) {
        std::cout.put(static_cast<char>(v & 255));
        v >>= 8;
    }
    check(!v);
}

void scan(const Observer& log, int live, const Counts& tally) {
    const auto& lives = log.lives;
    const int size = static_cast<int>(lives.size());
    check(size == 1 + N + tally.born);
    // Compare full canonical byte strings, never hash values alone.
    std::map<std::string, Rule> rules;
    std::unordered_map<Word, Rule*> words;
    std::vector<Rule*> labels(size);
    for (int i=1; i<size; ++i) {
        const auto& x = lives[i];
        check(x.slot >= 0 && x.slot < N && x.parent >= 0 && x.parent < i);
        check((i <= N) == (x.parent == 0) && (!x.end || x.end >= x.born));
        auto [p, fresh] = words.emplace(x.g, nullptr);
        if (fresh) p->second = &rules.try_emplace(canonical(x.g), Rule{x.g}).first->second;
        Rule* r = labels[i] = p->second;
        ++r->members;
        if (!x.end) ++r->terminal;
        if (!x.parent) ++r->founders;
    }
    // Reverse proposal order puts all descendants before each parent.
    std::vector<int> kin(size), continuous(size);
    int covered = 0, edits = 0;
    for (int i=size-1; i>0; --i) {
        const auto& x = lives[i];
        Rule& r = *labels[i];
        if (!x.end) {
            ++kin[i];
            ++continuous[i];
        }
        int p = x.parent;
        if (p) {
            edits += (x.g != lives[p].g);
            kin[p] += kin[i];
            if (labels[p] == &r) {
                check(!x.first_difference);
                continuous[p] += continuous[i];
                continue;
            }
        }
        covered += continuous[i];
        if (!p) continue;
        ++r.gains;
        r.retained += (continuous[i] > 0);
        r.kin_only += (kin[i] && !continuous[i]);
        r.zero += (x.end == x.born);
        r.read += (x.first_read != 0);
        r.changed += (x.first_difference != 0);
        check(!x.first_difference || (x.first_read && x.first_read <= x.first_difference));
        check(x.end != x.born || (x.cause == 2 && !x.first_read && !x.first_difference));
        // Last write in reverse order gives the first entry in forward order.
        r.first = i;
        r.tick = x.born;
        r.flags = (continuous[i] > 0) | ((kin[i] > 0) << 1) | ((x.end == x.born) << 2)
                | ((x.first_read > 0) << 3) | ((x.first_difference > 0) << 4);
    }
    check(covered == live && edits == tally.edits);
    put(words.size());
    put(rules.size());
    for (const auto& pair : rules) {
        const auto& graph = pair.first;
        const auto& r = pair.second;
        put(graph.size(), 1);
        std::cout.write(graph.data(), graph.size());
        put(r.word, 8);
        for (int n : {r.members, r.gains, r.terminal, r.retained, r.kin_only,
                      r.zero, r.read, r.changed, r.founders, r.first, r.tick, r.flags}) put(n);
    }
}
} // namespace census
