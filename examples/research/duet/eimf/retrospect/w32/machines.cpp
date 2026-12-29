// W32 historical controller observer. Test direct and delayed scalar descriptions.
#define PROBE_TEST
#include "probe.cpp"
#include <map>
#include <set>
namespace machine {
using namespace detached;
using Four = array<H,4>;
using Input = array<int,7>;
using Box = Projection::Box;
constexpr Input alphabet{12,24,40,48,56,72,84};
struct State {
    array<int,4> answers{};
    array<int,8> to{};
};

struct Automaton {
    const Circuit& net;
    const Program& prog;
    const Four& starts;
    Projection p;
    Box box;
    int index{}, diagonal{};
    bool delayed{};
    Input bias{};
    array<int,4> roots{};
    vector<State> graph;

    Automaton(const Circuit& a,const Program& prog,const Four& initial)
        :net(a),prog(prog),starts(initial),p(a,prog,{initial[0],initial[1]}) {
        // If a substitution specific to gap one fails at gap two, fall back
        // to the full raw system. No partially trusted alias is kept.
        bool valid=true;
        Pair bounds{initial[0],initial[0]};
        for (auto& h:starts) for (int i=0;i<net.n;++i) {
            valid&=h[i]==p.direction[i]*h[p.rep[i]];
            bounds[0][i]=min(h[i],bounds[0][i]);
            bounds[1][i]=max(h[i],bounds[1][i]);
        }
        if (!valid) {
            p.active=(1<<net.n)-1;
            p.aliases.clear();
            for (int i=0;i<net.n;++i) {
                p.rule[i]={net.sense[i],net.edge[i]};
                p.vote[i]=net.vote[i];
                p.rep[i]=i;
                p.direction[i]=1;
                p.aliases+=char('A'+i);
            }
        }
        box=p.enclosure(bounds);
    }

    bool formula(int i,bool lag) {
        if (!(p.active&(1<<i)) || (lag && p.rule[i].input)) return false;
        index=i;
        delayed=lag;
        auto& e=p.rule[i];
        diagonal=e.weight[i];
        for (int k=0;k<7;++k) {
            int x=alphabet[k], value=e.input*x;
            for (int j=0;j<i;++j) if (e.weight[j]) {
                // In the delayed description z is row i on the next step.
                // Thus its successor uses the parents' next values.
                auto w=lag?Projection::image(p.rule[j],box,x,x):box[j];
                if (w.lo!=w.hi) return false;
                value+=e.weight[j]*w.lo;
            }
            bias[k]=value;
        }
        return true;
    }
    int read(const H& h) const {
        return delayed?net.step(h,48)[index]:h[index];
    }
    int step(int z,int x) const {
        int k=find(alphabet.begin(),alphabet.end(),x)-alphabet.begin();
        check(k<7,"symbol");
        return clamp(diagonal*z+bias[k],-1023,1023);
    }

    bool generate() {
        graph.clear();
        vector<int> states;
        array<int,2047> ids{};
        ids.fill(-1);
        vector<H> witnesses;
        auto add=[&](int z,const H& example) {
            check(z==read(example),"projected state");
            int& id=ids[z+1023];
            if (id<0) {
                id=int(states.size());
                states.push_back(z);
                witnesses.push_back(example);
            }
            return id;
        };
        for (int j=0;j<4;++j) roots[j]=add(read(starts[j]),starts[j]);
        for (int pos=0;pos<int(states.size());++pos) {
            State state;
            int z=states[pos];
            H raw=witnesses[pos];
            for (int k=0;k<4;++k) {
                auto x=prog.cues[k].x;
                auto h=box;
                if (!delayed) h[index]={z,z};
                h=Partition::step(p,h,x[0]);
                if (delayed) h[index]={z,z};
                h=Partition::step(p,h,x[1]);
                auto offered=prog.cues[k].apply(net,raw);
                int act=net.choose(offered);
                if (!Partition::wins(net,p,h,act)) return false;
                state.answers[k]=act;
                int u=step(step(z,x[0]),x[1]);
                check(u==read(offered),"projected offer");
                for (int b=0;b<2;++b) {
                    int price=payment(act,5*b);
                    state.to[2*k+b]=add(step(u,price),net.step(offered,price));
                }
            }
            graph.push_back(state);
        }
        return true;
    }

    void minimize(ostream& os) const {
        vector<int> labels(graph.size(),0);
        int n=1, split[2]{}, depth=0;
        for (;;) {
            ++depth;
            map<array<int,12>,int> blocks;
            vector<int> fresh;
            for (const auto& state:graph) {
                array<int,12> key{};
                copy(state.answers.begin(),state.answers.end(),key.begin());
                for (int j=0;j<8;++j) key[j+4]=labels[state.to[j]];
                fresh.push_back(blocks.emplace(key,int(blocks.size())).first->second);
            }
            for (int j=0;j<2;++j) if (!split[j] && fresh[roots[2*j]]!=fresh[roots[2*j+1]])
                split[j]=depth;
            if (fresh==labels) break;
            check(int(blocks.size())>n,"strict refinement");
            labels.swap(fresh);
            n=int(blocks.size());
        }
        os<<','<<p.aliases<<','<<(delayed?"next":"row")<<','<<index<<','<<diagonal;
        for (int k:bias) os<<','<<k;
        os<<','<<graph.size()<<','<<n<<','<<depth-1<<','<<split[0]<<','<<split[1]<<'\n';
    }

    void solve(ostream& os) {
        for (bool lag:{false,true}) for (int i=0;i<net.n;++i)
            if (formula(i,lag) && generate()) {
                minimize(os);
                return;
            }
        os<<','<<p.aliases<<",unknown";
        for (int i=0;i<14;++i) os<<',';
        os<<'\n';
    }
};

int run() {
    int seed,uid;
    cout<<"seed,uid,width,aliases,mode,row,diagonal";
    for (int x:alphabet) cout<<",b"<<x;
    cout<<",reachable,classes,depth,gap1,gap2\n";
    while(cin>>seed>>uid) {
        Circuit net;
        net.decode(cin);
        H start{};
        for (int i=0;i<net.n;++i) cin>>start[i];
        int unused;
        for (int i=0;i<net.n+8;++i) cin>>unused;
        Program p;
        p.read(cin);
        for (int i=0;i<9;++i) cin>>unused;
        check(bool(cin),"entry");
        Four states;
        for (int b=0;b<2;++b) {
            Arm arm;
            arm.start=start;
            arm.play(net,p,b);
            for (int j=0;j<2;++j) states[2*j+b]=arm.after[j];
        }
        cout<<seed<<','<<uid<<','<<net.n;
        Automaton(net,p,states).solve(cout);
    }
    check(cin.eof(),"input");
    return 0;
}
}
int main() { return machine::run(); }
