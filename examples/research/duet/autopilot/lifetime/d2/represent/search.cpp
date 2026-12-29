// Reproduce the restricted search for starting examples. No world backend.
#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

namespace {
struct Row {
    int sense{}, w[4]{};
    int cost() const {
        int n = sense != 0;
        for (int a : w) n += a != 0;
        return n;
    }
    void show(int i) const {
        std::printf("(%d", sense);
        for (int j=0; j<=i; ++j) std::printf(",%d", w[j]);
        std::printf(") ");
    }
};

// One sign orientation per nonempty input vector, with arbitrary diagonal.
std::vector<Row> choices(int i) {
    std::vector<Row> rows;
    int stop = 3;
    for (int j=0; j<i; ++j) stop *= 3;
    for (int key=1; key<stop; ++key) {
        Row r;
        int code=key, first=0;
        for (int j=-1; j<i; ++j) {
            int value = code%3 == 2 ? -1 : code%3;
            if (!first) first = value;
            if (j<0) r.sense = value;
            else r.w[j] = value;
            code /= 3;
        }
        if (first < 0) continue;
        for (int self : {0,-1,1}) {
            r.w[i] = self;
            rows.push_back(r);
        }
    }
    return rows;
}

struct Vote {
    int good{}, bad{}, weight{1};
    Row row;
    void flip() { std::swap(good,bad); weight = -weight; }
};

struct Search {
    int readings[17][16]{}, targets[16]{}, stop[16]{}, hidden[17][4][16]{};
    int n, count{}, best{100};
    std::array<Row,3> bank;
    std::array<std::vector<Row>,4> options{choices(0),choices(1),choices(2),choices(3)};

    Search(int family, int lo, int hi) : n(lo == hi ? 8 : 16) {
        for (int i=0; i<n; ++i) {
            int a=(i>>2)&1, b=(i>>1)&1, c=i&1, t=1;
            targets[i] = (a^b^c) ? -1 : 1;
            auto cue = [&](int bit) {
                readings[t++][i] = bit ? 72 : 24;
                readings[t++][i] = bit^family ? 72 : 24;
            };
            cue(a);
            readings[t++][i] = b ? 12 : 84;
            readings[t++][i] = 48;
            cue(1-a);
            readings[t++][i] = b ? 84 : 12;
            for (int k=0; k<(i<8 ? lo : hi); ++k) readings[t++][i] = 48;
            cue(c);
            stop[i] = t-1;
        }
    }

    void apply(const Row& r, int j) {
        for (int t=1; t<=16; ++t) for (int i=0; i<16; ++i) {
            int x = readings[t][i] * r.sense;
            for (int k=0; k<=j; ++k) x += hidden[t-1][k][i] * r.w[k];
            hidden[t][j][i] = std::clamp(x,-1023,1023);
        }
    }

    void search(int depth=0, int cost=0) {
        if (depth < 3) {
            for (auto r : options[depth]) {
                bank[depth] = r;
                apply(r,depth);
                search(depth+1,cost+r.cost());
            }
            return;
        }
        // Three independent readout rows. Only the signs at the questions
        // matter here. Keep a least-cost representative of each sign class.
        std::map<std::pair<int,int>,int> lookup;
        std::vector<Vote> votes;
        for (auto r : options[3]) {
            apply(r,3);
            Vote v{0,0,1,r};
            for (int i=0; i<n; ++i) {
                int z = hidden[stop[i]][3][i] * targets[i];
                if (z>0) v.good |= (1<<i);
                if (z<0) v.bad |= (1<<i);
            }
            if (!v.good && !v.bad) continue;
            if (v.bad > v.good) v.flip();
            auto [it, added] = lookup.emplace(std::pair(v.good,v.bad),int(votes.size()));
            if (added) votes.push_back(v);
            else if (r.cost() < votes[it->second].row.cost()) votes[it->second] = v;
        }
        int m=int(votes.size());
        for (int i=0; i<m; ++i) {
            auto v = votes[i];
            v.flip();
            votes.push_back(v);
        }
        // A bad vote needs two good votes. A tie needs one.
        for (int i=0; i<2*m; ++i) for (int j=i+1; j<2*m; ++j) {
            const auto& a = votes[i];
            const auto& b = votes[j];
            if ((a.bad & ~b.good) || (b.bad & ~a.good)) continue;
            int tied = ((1<<n)-1) & (~(a.good|b.good) | a.bad | b.bad);
            for (int k=j+1; k<2*m; ++k) {
                const auto& c = votes[k];
                if ((c.good & tied) != tied || (c.bad & ~(a.good & b.good))) continue;
                ++count;
                int total = cost+a.row.cost()+b.row.cost()+c.row.cost();
                if (total >= best) continue;
                best = total;
                std::printf("cost=%d ", total);
                for (int h=0; h<3; ++h) bank[h].show(h);
                for (auto v : {a,b,c}) {
                    v.row.show(3);
                    std::printf("x%d ",v.weight);
                }
                std::printf("\n");
            }
        }
    }
};
}

int main() {
    for (int family : {0,1}) for (auto [lo,hi] : {std::pair(6,7), {6,6}, {7,7}}) {
        Search job(family,lo,hi);
        std::printf("family %d gaps %d,%d\n",family,lo,hi);
        job.search();
        std::printf("solutions %d\n",job.count);
    }
}
