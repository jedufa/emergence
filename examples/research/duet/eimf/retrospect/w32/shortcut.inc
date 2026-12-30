// Try small affine completions after the first cue reading. A candidate is
// admitted only after matching all four actions AND all eight updates on every
// reachable key of the already proved quotient.
using Proposal = std::array<std::array<int, 4>, 6>;

struct Entry {
    int a, b;
    std::array<int, 4> answer;
    std::array<std::array<int, 2>, 8> next;

    explicit Entry(std::istream& source) {
        auto number = [&]() {
            int low = source.get();
            int high = source.get();
            int value = 256*high + low;
            return value >= 32768 ? value-65536 : value;
        };
        a = number();
        b = number();
        for (int& v : answer) v = source.get();
        for (auto& pair : next) for (int& v : pair) v = number();
        if (!source) throw std::runtime_error("truncated quotient");
    }

    bool matches(const Folded& f, const Proposal& p, int i, int j, bool before) const {
        auto project = [&](const H& h, int k) {
            if (k < f.net.n) return h[k];
            const Row& row = f.net.rows[k - f.net.n];
            return row.bias + row.sum(h);
        };
        for (int cue = 0; cue < 4; ++cue) {
            auto [x, y] = f.net.cues[cue];
            H first{};
            for (int k = 0; k < f.net.n; ++k) {
                auto [bias, sense, u, v] = p[k];
                first[k] = clip(bias + sense*x + u*a + v*b);
            }
            if (before) first = f.net.step(first, x);
            H offered = f.net.step(first, y);
            int action = f.winner(offered, cue);
            if (action != answer[cue]) return false;
            for (int bit : {0, 1}) {
                H h = f.net.step(offered, price(action, bit));
                auto [left, right] = next[2*cue + bit];
                if (project(h, i) != left || project(h, j) != right) return false;
            }
        }
        return true;
    }
};

void shortcut(const Network& net, int keys, const char* path) {
    int left = read(0, 2*net.n-1), right = read(left+1, 2*net.n-1);
    bool before = read(0, 1);
    std::vector<Proposal> proposals(read(1, 4096));
    for (auto& p : proposals) for (int j = 0; j < net.n; ++j)
        for (int& v : p[j]) v = read(-16384, 16384);
    Folded f(net);
    f.load();
    std::ifstream source(path, std::ios::binary);
    std::vector<Entry> rows;
    rows.reserve(keys);
    for (int i = 0; i < keys; ++i) rows.emplace_back(source);
    if (source.peek() != std::char_traits<char>::eof()) throw std::runtime_error("extra quotient data");
    for (std::size_t k = 0; k < proposals.size(); ++k) {
        if (std::all_of(rows.begin(), rows.end(), [&](const Entry& row) {
                return row.matches(f, proposals[k], left, right, before);
            })) {
            std::cout << k << '\n';
            return;
        }
    }
    std::cout << "null\n";
}
