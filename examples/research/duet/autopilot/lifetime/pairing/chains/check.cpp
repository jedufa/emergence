// The wrapper renames the isolated check's entry point in a disposable build.
#include "../pilot/check.cpp"

int main() {
    diagonal::enabled = true;
    synthetic();
    unsigned entrants, births, first;
    while (std::cin >> entrants >> births >> first) {
        std::map<unsigned, Copies> pool[4];
        std::map<std::vector<Allele>, unsigned> labels;
        for (unsigned i = 0; i < entrants; ++i) {
            unsigned uid;
            std::string l, r;
            if (!(std::cin >> uid >> l >> r)) return 2;
            auto p = entrant(uid, l, r);
            for (auto& arm : pool) {
                const auto added = arm.emplace(uid, p);
                assert(added.second && uid < first);
            }
            // Label identical sequences by their first appearance.
            for (unsigned side : {0u, 1u})
                labels.emplace(p.genes.copy[side].bases, 2*uid+side);
        }
        for (unsigned i = 0; i < births; ++i) {
            unsigned x, y, completed;
            if (!(std::cin >> x >> y >> completed)) return 3;
            assert(x/2 != y/2);
            Response baseline{};
            for (unsigned j = 0; j < 4; ++j) {
                auto& history = pool[j];
                const auto& a = history.at(x/2);
                const auto& b = history.at(y/2);
                const auto ordinary = mixed(a, x%2, b, y%2);
                Copies out = ordinary;
                auto net = express(out);
                const auto arm = j == 0 ? Arm::ordinary : j == 1 ? Arm::sham : Arm::intact;
                const auto pick = (i % 2) ^ unsigned(j == 3);
                const bool installed = install(arm, completed, pick, a.genes, a.marks,
                                               b.genes, b.marks, out.genes, out.marks, net);
                const auto& target = installed && j >= 2 ? (pick ? b : a) : ordinary;
                verify(out, target);
                assert(out.genes.size() == ordinary.genes.size() && net.size() == out.genes.size());
                const auto panel = response(net);
                assert(panel == response(express(target)));
                if (j == 0) baseline = panel;
                if (j == 1) verify(out, pool[0].at(first+i));
                const auto& p = out.genes.copy;
                const auto& q = ordinary.genes.copy;
                const bool changed = p[0].bases != q[0].bases || p[1].bases != q[1].bases;
                std::cout << installed << ' ' << changed << ' ' << labels.at(p[0].bases)
                          << ' ' << labels.at(p[1].bases) << ' ' << (panel != baseline) << '\n';
                const auto added = history.emplace(first+i, std::move(out));
                assert(added.second);
            }
        }
    }
    return std::cin.eof() && std::cout.flush() ? 0 : 4;
}
