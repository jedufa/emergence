// No world is created or advanced. Each alternative is discarded at birth.
#include "../../../../experience/duplication/recurrence/experiment.cpp"
#include "operation.hpp"
#include <map>

namespace {
using namespace pairing;
using Response = std::array<int, 96>;
struct Copies {
    Pair genes;
    Descent marks;
};

Strand parse(const std::string& token) {
    assert(token.size() >= 1 && token[0] == 's');
    int width = 0;
    while (width <= 6 && length(width) < int(token.size())-1) ++width;
    assert(width <= 6 && length(width) == int(token.size())-1);
    Strand strand;
    strand.reset(width);
    for (int i = 0; i < length(width); ++i) {
        assert('0' <= token[i+1] && token[i+1] <= '6');
        strand.bases[i] = Allele(token[i+1]-'3');
    }
    return strand;
}

Copies entrant(unsigned uid, const std::string& left, const std::string& right) {
    Copies r;
    r.genes.copy[0] = parse(left);
    r.genes.copy[1] = parse(right);
    // The compact archive omits marks and silent counters. Use synthetic
    // values, including a parental temporary flag that must never travel.
    r.marks.twin = 0;
    for (int i : {0, 1}) {
        for (int k = 0; k < states; ++k)
            r.genes.silent[k][i] = int((uid + 2*k + i) % 7);
        const auto& strand = r.genes.copy[i];
        for (int k = 0; k < length(strand.size); ++k)
            if (strand.read(k) && ((uid+k+i) & 1u)) r.marks.side[i].set(k);
    }
    return r;
}

Copies mixed(const Copies& a, int x, const Copies& b, int y) {
    Copies out;
    for (int i : {0, 1}) {
        const auto& src = i ? b : a;
        const int j = i ? y : x;
        out.genes.copy[i] = src.genes.copy[j];
        out.marks.side[i] = src.marks.side[j];
        for (int k = 0; k < states; ++k) out.genes.silent[k][i] = src.genes.silent[k][j];
    }
    return out;
}

void verify(const Copies& out, const Copies& target) {
    assert(out.marks.twin == -1);
    for (int i : {0, 1}) {
        assert(out.genes.copy[i].size == target.genes.copy[i].size);
        assert(out.genes.copy[i].bases == target.genes.copy[i].bases);
        assert(out.marks.side[i] == target.marks.side[i]);
        for (int k = 0; k < states; ++k)
            assert(out.genes.silent[k][i] == target.genes.silent[k][i]);
    }
}

Response response(Circuit net) {
    Response result{};
    assert(std::all_of(net.h.begin(), net.h.end(), [](int x) { return x == 0; }));
    for (int word = 0; word < 16; ++word) {
        std::fill(net.h.begin(), net.h.end(), 0);
        for (int bit = 3; bit >= 0; --bit) net.step((word >> bit) & 1 ? 84 : 12, 1023);
        int score[7];
        net.scores(net.h.data(), 96, score);
        for (int k = 1; k < 7; ++k) result[6*word+k-1] = score[k]-score[0];
    }
    return result;
}

Circuit express(const Copies& x) {
    Circuit net;
    net.express(x.genes, false);
    return net;
}

bool same_pair(const Copies& x, const Copies& y) {
    const auto& a = x.genes.copy;
    const auto& b = y.genes.copy;
    return (a[0].bases == b[0].bases && a[1].bases == b[1].bases)
        || (a[0].bases == b[1].bases && a[1].bases == b[0].bases);
}

// Return one five-bit record per birth. Bits 1 and 2 give sequence changes,
// bits 3 and 4 give motor-panel changes, in parent order.
int compare(const Copies& a, const Copies& b, const Copies& child) {
    const bool match = child.genes.size() == a.genes.size() && a.genes.size() == b.genes.size();
    const auto reference = response(express(child));
    int code = int(match);
    for (unsigned pick : {0u, 1u}) {
        const auto& donor = pick ? b : a;
        for (auto arm : {Arm::ordinary, Arm::sham, Arm::intact}) {
            Copies copy = child;
            auto net = express(copy);
            const bool edited = install(arm, 57601, pick, a.genes, a.marks, b.genes, b.marks,
                                        copy.genes, copy.marks, net);
            assert(edited == (arm != Arm::ordinary && match));
            const auto& target = arm == Arm::intact && match ? donor : child;
            verify(copy, target);
            const auto actual = response(net);
            if (arm == Arm::intact && match) {
                assert(actual == response(express(donor)));
                if (!same_pair(copy, child)) code |= 2 << pick;
                if (actual != reference) code |= 8 << pick;
            } else assert(actual == reference);
        }
    }
    return code;
}

void synthetic() {
    // All widths one. Ordinary is a double gather pair. Either parent
    // has half that motor contrast, so both contrasts must register.
    const auto a = entrant(1, "s4333333433", "s");
    const auto b = entrant(2, "s", "s4333333433");
    const auto c = mixed(a, 0, b, 1);
    assert(compare(a, b, c) == 31);
    assert(compare(a, b, mixed(a, 1, b, 0)) == 0); // empty child
    const auto empty = entrant(3, "s", "s");
    assert(compare(a, empty, mixed(a, 0, empty, 1)) == 0);
    assert(compare(empty, empty, mixed(empty, 0, empty, 1)) == 1);
    assert(compare(a, b, mixed(a, 0, b, 0)) == 1); // different order, same pair
    unsigned seen = 0;
    for (unsigned uid = 1; uid <= 128; ++uid) {
        const auto k = selector({173u, 47u}, uid);
        assert(k == selector({173u, 47u}, uid) && k < 2);
        seen |= 1u << k;
    }
    assert(seen == 3);
    for (auto tick : {57600, 57601, 64800, 64801}) {
        Copies x = c;
        auto net = express(x);
        const bool inside = tick == 57601 || tick == 64800;
        const bool edited = install(Arm::intact, tick, 0, a.genes, a.marks, b.genes, b.marks,
                                    x.genes, x.marks, net);
        assert(edited == inside);
        verify(x, inside ? a : c);
    }
}
}

int main() {
    diagonal::enabled = true;
    synthetic();
    unsigned entrants, births, first;
    while (std::cin >> entrants >> births >> first) {
        std::map<unsigned, Copies> pool;
        for (unsigned i = 0; i < entrants; ++i) {
            unsigned uid;
            std::string l, r;
            if (!(std::cin >> uid >> l >> r)) return 2;
            const auto added = pool.emplace(uid, entrant(uid, l, r));
            assert(added.second && uid < first);
        }
        for (unsigned i = 0; i < births; ++i) {
            unsigned x, y;
            if (!(std::cin >> x >> y)) return 3;
            assert(x/2 != y/2);
            const auto& a = pool.at(x/2);
            const auto& b = pool.at(y/2);
            auto child = mixed(a, x%2, b, y%2);
            std::cout << compare(a, b, child) << '\n';
            // Keep only the original donation for the next birth.
            const auto added = pool.emplace(first+i, std::move(child));
            assert(added.second);
        }
    }
    return std::cin.eof() && std::cout.flush() ? 0 : 4;
}
