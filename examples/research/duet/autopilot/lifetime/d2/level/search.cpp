// Isolated controller search on 16 fixed inputs. No world backend.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using Row = std::array<int,7>;  // scalar, all earlier rows and self
using Mask = std::uint64_t;
struct Output {
    Row row;
    std::array<int,16> votes;
};

struct Search {
    short trace[7][17][16]{}; // row 0 is the supplied reading
    int target[16]{};
    std::vector<Row> choices[6];
    Mask masks[5][5]{};
    Output bank[5], columns[363];
    std::pair<int,int> opposed[136];
    int ncolumns{}, nconstraints{};
    long long banks{}, examined{}, eligible{}, tried{};

    Search() {
        for (int i=0; i<16; ++i) {
            int s=(i&4)?-1:1, h=(i&2)?-1:1, q=(i&1)?-1:1, t=0;
            auto cue = [&](int v) {
                for (int k=0; k<2; ++k) trace[0][++t][i] = 48-24*v;
            };
            cue(s);
            trace[0][++t][i] = 48+36*h;
            trace[0][++t][i] = 48;
            cue(-s);
            trace[0][++t][i] = 48-36*h;
            for (int k=0; k<6+(i>=8); ++k) trace[0][++t][i] = 48;
            cue(q);
            target[i] = s*h*q;
        }
        // Keep one orientation per nonempty source vector and all three diagonals.
        for (int n=1, limit=3; n<=5; ++n,limit*=3) {
            for (int key=1; key<limit; ++key) {
                Row row{};
                int code=key, first=0;
                for (int j=0; j<n; ++j) {
                    row[j] = code%3 == 2 ? -1 : code%3;
                    if (!first) first = row[j];
                    code /= 3;
                }
                if (first < 0) continue;
                for (int self : {0,-1,1}) {
                    row[n] = self;
                    choices[n].push_back(row);
                }
            }
        }
        for (int a=-2; a<=2; ++a) for (int b=-2; b<=2; ++b) {
            for (int u=-3; u<=3; ++u) for (int v=-3; v<=3; ++v) {
                if (a*u+b*v>0) masks[a+2][b+2] |= Mask(1)<<((u+3)*7+v+3);
            }
        }
    }

    template<int n> unsigned compute(const Row& row, Output& out) {
        // A pre-clamp sum is bounded by 84+5*1023, safe in a signed short.
        std::array<short,16> before{};
        for (int t=1; t<=16; ++t) {
            for (int i=0; i<16; ++i) {
                short x = trace[0][t][i] * row[0];
                for (int j=1; j<n; ++j) x += trace[j][t-1][i]*row[j];
                x += before[i]*row[n];
                before[i] = std::clamp(x, short(-1023), short(1023));
                trace[n][t][i] = before[i];
            }
        }
        out.row = row;
        unsigned code = 0;
        for (int i=0; i<16; ++i) {
            int x = trace[n][15+(i>=8)][i];
            int vote = (x>0)-(x<0);
            out.votes[i] = vote*target[i];
            code |= unsigned(vote+1)<<(2*i);
        }
        return code;
    }

    void prepare() {
        // If two target-oriented prefixes add to zero, the terminal
        // votes alone must have a positive sum on the two examples.
        nconstraints = 0;
        for (int i=0; i<16; ++i) for (int j=0; j<=i; ++j) {
            bool opposite = true;
            for (int k=1; k<=4; ++k) opposite &= bank[k].votes[i]+bank[k].votes[j] == 0;
            if (opposite) opposed[nconstraints++] = {i,j};
        }
        // Use the first representative of each terminal sign class up
        // to negation. Full 32-bit keys disambiguate any hash collisions.
        unsigned seen[1024]{};
        ncolumns = 0;
        for (auto row : choices[5]) {
            Output out;
            unsigned key = compute<5>(row,out);
            key = std::max(key,0xaaaaaaaaU-key)+1U;
            unsigned k = (key*2654435761U)>>22;
            while (seen[k] && seen[k]!=key) k = (k+1)%1024;
            if (seen[k]) continue;
            seen[k] = key;
            columns[ncolumns++] = out;
        }
    }

    bool test(const Output& x, const Output& y) {
        ++examined;
        Mask valid = (Mask(1)<<49)-1;
        for (int k=0; k<nconstraints && valid; ++k) {
            auto [i,j] = opposed[k];
            valid &= masks[x.votes[i]+x.votes[j]+2][y.votes[i]+y.votes[j]+2];
        }
        if (!valid) return false;
        ++eligible;
        while (valid) {
            int code = std::countr_zero(valid);
            valid &= valid-1;
            int u=code/7-3, v=code%7-3;
            int suffix[16];
            for (int i=0; i<16; ++i) suffix[i] = x.votes[i]*u + y.votes[i]*v;
            for (int a=-3; a<=3; ++a) for (int b=-3; b<=3; ++b)
            for (int c=-3; c<=3; ++c) for (int d=-3; d<=3; ++d) {
                ++tried;
                bool ok = true;
                for (int i=0; i<16; ++i) {
                    int margin = suffix[i]+a*bank[1].votes[i]+b*bank[2].votes[i]+
                                 c*bank[3].votes[i]+d*bank[4].votes[i];
                    if (margin<=0) { ok=false; break; }
                }
                if (!ok) continue;
                std::printf("%d %d %d %d %d %d\n",a,b,c,d,u,v);
                for (int j=1; j<=6; ++j) {
                    Row row = j<5 ? bank[j].row : (j==5 ? x.row : y.row);
                    if (j==6) std::swap(row[5],row[6]); // no E to F link
                    for (int k=0; k<=j; ++k) std::printf("%d%c",row[k],k==j ? '\n' : ' ');
                }
                return true;
            }
        }
        return false;
    }

    template<int n> bool find() {
        for (auto row : choices[n]) {
            compute<n>(row,bank[n]);
            if constexpr (n<4) {
                if (find<n+1>()) return true;
            } else {
                ++banks;
                prepare();
                for (int i=0; i<ncolumns; ++i) for (int j=0; j<=i; ++j) {
                    if (test(columns[i],columns[j])) return true;
                }
            }
        }
        return false;
    }
};
}

int main() {
    Search job;
    if (!job.find<1>()) return 1;
    std::printf("%lld %lld %lld %lld\n",job.banks,job.examined,job.eligible,job.tried);
}
