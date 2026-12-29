// Included after the simulator's genome and population definitions.
#include <fstream>
#include <set>
#include <stdexcept>

namespace descent {
constexpr int last = 262144;

bool match(const Genome& g, int initial) {
    // Product with a six-state observer. State bits are sign, reversal
    // prediction and a flag that the current reversal was already applied.
    struct Pair {int row, target, started;};
    std::array<Pair,96> queue;
    bool seen[8][6][2]{};
    int head=0,tail=0;
    auto push = [&](int row,int target,int started) {
        if (!seen[row][target][started]) {
            seen[row][target][started]=true;
            queue[tail++]={row,target,started};
        }
    };
    push(0,initial,0);
    while (head<tail) {
        auto [row,t,started]=queue[head++];
        int pref=t&1;
        for (int k=0;k<3;++k) {
            if (k==1 && !started) continue;
            bool eat=k==2*pref;
            if (((g.code[row]>>k)&1)!=eat) return false;
            const int j=8+6*row+2*k;
            if (k==1) {
                int next=(t==2 || t==3) ? 4+(pref^1) : t;
                push(g.code[j],next,1);
            } else {
                int next=t>=4 ? 2+pref : t;
                push(g.code[j],eat ? next^3 : next,1);
                if (eat) push(g.code[j+1],next,1);
            }
        }
    }
    return true;
}

int behavior(const Genome& g) {
    auto begin=g.code.begin();
    if (std::count(begin,begin+8,1)<3 || std::count(begin,begin+8,4)<3) return -1;
    // A transient birth row may take a blank that cannot arrive at birth.
    // Test all starts using the legal first observation, a signed offer.
    for (int j=0;j<4;++j) if (match(g,j)) return j;
    return -1;
}

struct Life {
    Genome g;
    int parent, born, sign, mode, label, entry;
    int end=last+1, children=0;
    char status='L';
    bool copy=false, trace=false;
};
struct Counts {
    int members=0,end=0,final=0,exits=0;
};

struct Recorder {
    std::string base;
    std::ofstream events, extra, earlier;
    std::set<int> focus;
    std::array<int,N> ids{};
    std::vector<Life> lives;
    std::array<int,N> pending{};
    int proposed=0,placed=0;
    explicit Recorder(int id,const Colony& initial):
        base(std::to_string(id)), events(base+".events"), extra(base+".extra"), earlier(base+".earlier"), lives(N+1) {
        std::ifstream watch(base+".watch");
        for (int i;watch>>i;) focus.insert(i);
        lives.reserve(800000);
        for (int j=0;j<N;++j) {
            const auto& x=initial[j];
            if (x.energy<=0) continue;
            ids[j]=j+1;
            assert(behavior(x.g)==-1);
            lives[j+1]={x.g,0,0,x.sign,x.rule,-1,0};
        }
    }
    void start() {
        assert(placed==proposed);
        proposed=placed=0;
    }
    void act(int tick,int slot,const Rich& x,int cue,int eat,int change,int next) {
        int i=ids[slot];
        assert(i>0);
        if (lives[i].entry!=i && !lives[i].trace) return;
        auto& stream=!lives[i].entry ? earlier : (lives[i].entry==i ? events : extra);
        stream<<i<<' '<<tick<<' '<<cue<<' '<<x.sign<<' '<<x.rule<<' '<<x.state
              <<' '<<eat<<' '<<change<<' '<<next<<' '<<x.energy<<' '<<x.gap<<'\n';
    }
    void remove(int tick,int j,char how) {
        int id=ids[j];
        assert(id && lives[id].status=='L');
        lives[id].end=tick;
        lives[id].status=how;
        ids[j]=0;
    }
    void birth(int tick,int slot,const Rich& kid) {
        int id=int(lives.size()),p=ids[slot];
        Life& mom=lives[p];
        ++mom.children;
        int label=mom.g.code==kid.g.code ? mom.label : behavior(kid.g);
        int root=label<0 ? 0 : (mom.entry ? mom.entry : id);
        bool copy=(id==root && focus.count(id)) ||
                  (mom.copy && kid.g.code==mom.g.code);
        bool trace=root!=id && (copy || focus.count(id));
        lives.push_back({kid.g,p,tick,kid.sign,kid.rule,label,root});
        lives.back().copy=copy;
        lives.back().trace=trace;
        pending[proposed++]=id;
    }
    void place(int tick,int slot) {
        if (ids[slot]) remove(tick,slot,'X');
        ids[slot]=pending[placed++];
    }
    void finish(const Colony& final) {
        assert(proposed==placed);
        std::ofstream totals(base+".totals"), entries(base+".entries");
        std::ofstream copies(base+".copies"), precursors(base+".precursors");
        std::ofstream path(base+".path"), end(base+".residents");
        std::map<int,Counts> groups;
        int exits=0,carriers=0,acted=0;
        std::vector<int> delta(last+2);
        for (int i=N+1;i<int(lives.size());++i) {
            const auto& x=lives[i];
            if (x.trace)
                (x.entry ? copies : precursors)<<i<<' '<<x.parent<<' '<<x.born<<' '<<x.end<<' '<<x.status<<' '
                      <<x.children<<' '<<x.sign<<' '<<x.mode<<' '<<x.label<<' '
                      <<x.g.text()<<' '<<x.entry<<' '<<x.copy<<'\n';
            int old=lives[x.parent].entry;
            if (!x.entry) {
                if (old) {++groups[old].exits; ++exits;}
                continue;
            }
            auto& group=groups[x.entry];
            ++group.members;
            group.end=std::max(group.end,x.end);
            group.final+=x.end>last;
            ++carriers;
            acted+=std::min(last,x.end)>x.born;
            ++delta[x.born];
            --delta[x.end];
        }
        assert(!groups.empty());
        std::set<int> keep;
        int first=groups.begin()->first;
        for (auto [i,group] : groups) {
            const auto& x=lives[i];
            int prior=x.parent;
            while (prior && !lives[prior].entry) prior=lives[prior].parent;
            entries<<i<<' '<<x.parent<<' '<<x.born<<' '<<x.end<<' '<<x.status<<' '
                   <<x.children<<' '<<x.sign<<' '<<x.mode<<' '<<x.label<<' '
                   <<x.g.text()<<' '<<lives[x.parent].g.text()<<' '<<prior<<' '
                   <<(prior ? lives[prior].g.text() : "-")<<' '<<group.members<<' '
                   <<group.end<<' '<<group.final<<' '<<group.exits<<'\n';
            if (i==first) for (int j=i;j;j=lives[j].parent) keep.insert(j);
        }
        for (int slot=0;slot<N;++slot) {
            int i=ids[slot];
            assert(bool(i)==(final[slot].energy>0));
            if (!i) continue;
            const auto& x=lives[i];
            assert(x.end>last && x.g.code==final[slot].g.code);
            end<<i<<' '<<slot<<' '<<x.g.text()<<' '<<x.entry<<' '<<x.label<<'\n';
            if (x.entry) for (int j=i;j;j=lives[j].parent) keep.insert(j);
        }
        for (int i : keep) {
            const auto& x=lives[i];
            path<<i<<' '<<x.parent<<' '<<x.born<<' '<<x.end<<' '<<x.children
                <<' '<<x.label<<' '<<x.entry<<' '<<x.g.text()<<'\n';
        }
        int n=0,peak=0;
        totals<<lives.size()-N-1<<' '<<groups.size()<<' '<<carriers<<' '<<acted<<' '<<exits;
        for (int t=1;t<=last;++t) {
            int after=n+delta[t];
            if (bool(n)!=bool(after)) totals<<' '<<t;
            n=after;
            peak=std::max(peak,n);
        }
        totals<<' '<<peak<<' '<<n<<'\n';
        if (!earlier.flush() || !precursors.flush() || !extra.flush() || !copies.flush() || !events.flush() || !totals.flush() || !path.flush() || !end.flush() || !entries.flush())
            throw std::runtime_error("recorder output");
    }
};
} // namespace descent
