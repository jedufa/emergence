// Replay only input scalars. No target, schedule, UID or trial index is supplied.
#include "../../../experience/duplication/recurrence/experiment.cpp"

int main() {
    int n0;
    while (std::cin >> n0) {
        int n1, gain, diagonal_on, length;
        std::cin >> n1 >> gain >> diagonal_on >> length;
        assert(std::cin && n0 >= 0 && n1 >= 0 && std::max(n0,n1) <= 6);
        assert(gain == 96 && (diagonal_on == 0 || diagonal_on == 1));
        assert(length > 0 && length <= 242);
        diagonal::enabled = diagonal_on;
        growth::Pair genes;
        for (int s=0; s<2; ++s) {
            genes.copy[s].reset(s ? n1 : n0);
            for (auto& b : genes.copy[s].bases) {
                int v;
                std::cin >> v;
                assert(std::cin && v >= -3 && v <= 3);
                b = v;
            }
        }
        growth::Circuit a;
        a.express(genes,false);
        for (auto& h : a.h) {
            std::cin >> h;
            assert(std::cin && h >= -1023 && h <= 1023);
        }
        int base[7];
        for (auto& v : base) std::cin >> v;
        for (int t=0; t<length; ++t) {
            int value;
            std::cin >> value;
            assert(std::cin && value >= 0 && value <= 1023);
            a.step(value,growth::limit);
            int scores[7];
            a.scores(a.h.data(),gain,scores);
            std::cout << value;
            for (int v : a.h) std::cout << ',' << v;
            for (int k=0; k<7; ++k) {
                scores[k] += base[k];
                std::cout << ',' << scores[k];
            }
            std::cout << ',' << std::max_element(scores,scores+7) - scores << '\n';
        }
    }
    return std::cin.eof() ? 0 : 1;
}
