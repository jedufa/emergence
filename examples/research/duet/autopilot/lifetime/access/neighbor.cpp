// Detached cold starts. Task truth stays outside the recurrence controller.
#include "../../../experience/duplication/recurrence/experiment.cpp"

namespace access_probe {
struct Setup {
    int cue[4][2], keys[64], changes[2], gaps[2], initial[4], base[7];

    int target(int key,int trial,bool reverse) const {
        return 5 * (initial[key] ^ int(reverse) ^ int(changes[0]<=trial && trial<changes[1]));
    }
};

struct Response {
    growth::Values state;
    std::array<int,7> scores;
    int action;
};

Response decide(growth::Circuit& a, const Setup& t, int key, int code) {
    for (int x : t.cue[key]) a.step(x - ((code==1 || code>=3) ? 48 : 0), growth::limit);
    Response r;
    r.state=a.h;
    a.scores(a.h.data(),96,r.scores.data());
    for (int k=0;k<7;++k) r.scores[k]+=t.base[k];
    r.action=int(std::max_element(r.scores.begin(),r.scores.end())-r.scores.begin());
    return r;
}

std::vector<int> measure(const growth::Pair& g, const Setup& t, int code) {
    std::array<Response,8> probes;
    std::vector<int> metrics;
    int hidden=0, scores=0, wins=0, matched[2]{};
    bool screen=true;
    for (int reverse=0;reverse<2;++reverse) {
        growth::Circuit a;
        a.express(g,false);
        int post[2]{},last[2]{},hits=0,misses=0;
        for (int i=0;i<64;++i) {
            const int key=t.keys[i];
            const int choice=decide(a,t,key,code).action;
            const bool hit=choice==t.target(key,i,reverse);
            const bool missed=choice!=0 && choice!=5;
            hits+=hit;
            misses+=missed;
            for (int j=0;j<2;++j) {
                const int k=i-t.changes[j];
                if (0<=k && k<16) {
                    post[j]+=hit;
                    if (k>=8) last[j]+=hit;
                }
            }
            const int feedback=missed ? 48 : hit ? 84 : 12;
            a.step(feedback-(code>=2 ? 48 : 0),growth::limit);
            if (i==27 || i==47) {
                int gap=i==27 ? 0 : 1;
                for (int k=0;k<t.gaps[gap];++k) a.step(code==4 ? 0 : 48,growth::limit);
                for (int q=0;q<4;++q) {
                    auto fork=a;
                    const auto result=decide(fork,t,q,code);
                    auto& other=probes[gap*4+q];
                    if (!reverse) other=result;
                    else {
                        hidden+=other.state!=result.state;
                        scores+=other.scores!=result.scores;
                        wins+=other.action!=result.action;
                        matched[gap]+=other.action==t.target(q,i+1,false)
                                      && result.action==t.target(q,i+1,true);
                    }
                }
            }
        }
        for (int j=0;j<2;++j) screen=screen && post[j]>=12 && last[j]>=6;
        for (int x : {hits,misses,post[0],post[1],last[0],last[1]}) metrics.push_back(x);
    }
    screen=screen && matched[0]>=3 && matched[1]>=3;
    for (int x : {hidden,scores,wins,matched[0],matched[1],int(screen)}) metrics.push_back(x);
    return metrics;
}

// Compare expressed coefficients, including rows that never receive input.
std::vector<int> expression(const growth::Pair& g) {
    std::vector<int> v;
    for (int i=0;i<g.size();++i) {
        v.push_back(growth::sgn(g.get(growth::input(i))));
        for (int j=0;j<=i;++j) v.push_back(growth::sgn(g.get(growth::link(i,j))));
        for (int k=0;k<7;++k) v.push_back(g.get(growth::motor(i,k)));
    }
    return v;
}

void survey(unsigned seed, growth::Pair& g, const Setup& t) {
    const auto original=g;
    const auto expressed=expression(g);
    std::array<std::vector<int>,5> reference;
    for (int arm=0;arm<5;++arm) reference[arm]=measure(g,t,arm);
    int ordinal=0;
    auto record=[&](int side,int site,int delta,bool changed) {
        const bool different=expression(g)!=expressed;
        std::cout << seed << ' ' << ordinal++ << ' ' << side << ' ' << site
                  << ' ' << delta << ' ' << int(changed) << ' ' << int(different);
        for (int code=0;code<5;++code) {
            const auto scores=measure(g,t,code);
            if (!different) assert(scores==reference[code]);
            for (int v : scores) std::cout << ' ' << v;
        }
        std::cout << '\n';
    };
    record(-1,-1,0,false);
    for (int s=0;s<2;++s) {
        auto& bases=g.copy[s].bases;
        const int length=int(bases.size());
        std::vector<int> covers(length);
        for (int d=0;d<std::max(22,length);++d) {
            const int k=growth::legacy(d);
            if (k<length) covers[k]++;
        }
        for (int site=0;site<length;++site) {
            assert(covers[site]==1);
            const auto saved=bases[site];
            for (int delta : {-1,1}) {
                bases[site]=std::clamp(int(saved)+delta,-3,3);
                record(s,site,delta,bases[site]!=saved);
                bases[site]=saved;
            }
        }
        assert(bases==original.copy[s].bases);
    }
    assert(expression(g)==expressed);
    for (int arm=0;arm<5;++arm) assert(measure(g,t,arm)==reference[arm]);
}
}

int main() {
    unsigned seed;
    diagonal::enabled=true;
    while (std::cin>>seed) {
        growth::Pair g;
        for (auto& strand : g.copy) {
            int n;
            std::cin>>n;
            assert(std::cin && 0<=n && n<=6);
            strand.reset(n);
            for (auto& b : strand.bases) {
                int x;
                std::cin>>x;
                assert(std::cin && -3<=x && x<=3);
                b=x;
            }
        }
        access_probe::Setup t{};
        for (auto& v:t.base) std::cin>>v;
        for (auto& row:t.cue) for (auto& v:row) std::cin>>v;
        for (auto& k:t.keys) { std::cin>>k; assert(std::cin && 0<=k && k<4); }
        for (auto& v:t.initial) { std::cin>>v; assert(std::cin && (v==0 || v==1)); }
        for (auto& v:t.changes) std::cin>>v;
        for (auto& v:t.gaps) { std::cin>>v; assert(std::cin && 19<=v && v<=25); }
        access_probe::survey(seed,g,t);
    }
    return std::cin.eof() ? 0 : 1;
}
