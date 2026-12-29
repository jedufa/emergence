// Independent forward calculation. Visit each undirected edge once per step.
// Transfer mass from the lower score, or diffuse the signed difference on a tie.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int size = 177147, groups = 8;
using Mass = std::array<double,3>;  // blank, one in eight / blank, all / uniform, all
struct Edge { int a,b; };

int main() {
    std::vector<int> net(size), terms(size), group(size);
    for (int i=0; i<size; ++i) {
        if (!(std::cin >> net[i] >> terms[i] >> group[i]) ||
            group[i] < -1 || group[i] >= groups) return 1;
    }
    const int best = *std::max_element(net.begin(),net.end());
    std::vector<Edge> improve, ties;
    // In blocks of 3k, the first two thirds each have a valid +k proposal.
    for (int k=1; k<size; k*=3) {
        for (int base=0; base<size; base+=3*k) {
            for (int a=base; a<base+2*k; ++a) {
                int b = a+k;
                if (net[a] == net[b]) ties.push_back({a,b});
                else improve.push_back(net[a]<net[b] ? Edge{a,b} : Edge{b,a});
            }
        }
    }
    if (improve.size()+ties.size() != 11*2*(size/3)) return 2;
    auto order = [](Edge a, Edge b) { return a.a<b.a || (a.a==b.a && a.b<b.b); };
    std::sort(improve.begin(),improve.end(),order);
    std::sort(ties.begin(),ties.end(),order);
    std::cout << improve.size() << ' ' << ties.size() << '\n' << std::setprecision(17);
    std::vector<Mass> p(size, Mass{0.,0.,1./size}), q(size);
    p[size/2][0] = p[size/2][1] = 1.;
    const Mass neutral{1./176,1./22,1./22};
    constexpr std::array<int,9> times{0,1,2,4,16,64,256,1024,4096};
    for (int step=0; ; ++step) {
        if (std::binary_search(times.begin(),times.end(),step)) {
            for (int j=0; j<3; ++j) {
                std::array<long double,groups> buckets{};
                long double total=0, top=0, positive=0, energy=0, active=0;
                for (int i=0; i<size; ++i) {
                    const long double mass = p[i][j];
                    if (mass < -1.e-14L) throw std::runtime_error("negative mass");
                    total += mass;
                    if (net[i]==best) top += mass;
                    if (net[i]>0) positive += mass;
                    energy += mass*net[i];
                    active += mass*terms[i];
                    if (group[i]>=0) buckets[group[i]] += mass;
                }
                if (std::abs(total-1)>1.e-10L) throw std::runtime_error("total mass");
                std::cout << step << ' ' << j << ' ' << top << ' ' << positive
                          << ' ' << energy << ' ' << active;
                for (auto v : buckets) std::cout << ' ' << v;
                std::cout << '\n';
            }
        }
        if (step==times.back()) break;
        q=p; // Rejections, including out-of-range proposals, stay at their origin.
        for (auto [a,b] : improve) {
            for (int j=0; j<3; ++j) {
                const double amount = p[a][j]*(1./22);
                q[a][j] -= amount;
                q[b][j] += amount;
            }
        }
        for (auto [a,b] : ties) {
            for (int j=0; j<3; ++j) {
                const double amount = (p[a][j]-p[b][j])*neutral[j];
                q[a][j] -= amount;
                q[b][j] += amount;
            }
        }
        p.swap(q);
    }
}
