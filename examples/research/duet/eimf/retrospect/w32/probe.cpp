// External W32 detached observer, C++20. No code path writes into the reference simulator.
// WITH_DUET rechecks *every* raw update and score using the temporary CPU actor build.
#ifdef WITH_DUET
#include "../../../experience/duplication/recurrence/experiment.cpp"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <vector>

namespace detached {
using namespace std;
using H = array<int,6>;
using Pair = array<H,2>;
using Scores = array<int,7>;
using Digits = array<string,2>;
using Mask = uint64_t;
struct Stats {
    Mask updates{}, clips{}, scores{}, ties{}, members{};
} stats;
void check(bool valid, const char* message) {
    if (!valid) throw runtime_error(message);
}
int signof(int x) { return (x>0)-(x<0); }
int win(const Scores& scores) {
    return int(max_element(scores.begin(),scores.end()) - scores.begin());
}
int payment(int a, int correct) {
    return (a==0 || a==5) ? (a==correct ? 84 : 12) : 48;
}
int changed(const Pair& p) {
    int m=0;
    for (int i=0;i<6;++i) if(p[0][i]!=p[1][i]) m|=1<<i;
    return m;
}
int count(Mask m) { return popcount(m); }

struct Circuit {
    int n{};
    H sense{};
    array<H,6> edge{};
    array<Scores,6> vote{};
    Scores base{};
#ifdef WITH_DUET
    growth::Circuit native;
#endif
    void decode(istream& stream) {
        array<int,90> g{};
#ifdef WITH_DUET
        diagonal::enabled=true;
        growth::Pair genes;
#endif
        for (int s=0;s<2;++s) {
            int w=0;
            stream>>w;
            check(0<=w && w<=6,"width");
            n=max(n,w);
#ifdef WITH_DUET
            genes.copy[s].reset(w);
#endif
            for (int j=0;j<w*(w+9);++j) {
                int a=0;
                stream>>a;
                check(-3<=a && a<=3,"allele");
                g[j]+=a;
#ifdef WITH_DUET
                genes.copy[s].bases[j]=a;
#endif
            }
        }
#ifdef WITH_DUET
        native.express(genes,false);
        check(n==native.size() && growth::limit==1023,"native bounds");
#endif
        for (int i=0;i<n;++i) {
            int k=i*(i+9);
            sense[i]=signof(g[k]);
            for (int j=0;j<=i;++j) edge[i][j]=signof(g[k+9+2*j]);
            for (int j=0;j<7;++j) vote[i][j]=96*g[k+2+j];
        }
        for (int& v:base) stream>>v;
    }
    H step(const H& h, int x) const {
        H result{};
        ++stats.updates;
        for (int i=0;i<n;++i) {
            int z=x*sense[i];
            for (int j=0;j<=i;++j) z+=h[j]*edge[i][j];
            result[i]=clamp(z,-1023,1023);
            stats.clips+=(result[i]!=z);
        }
#ifdef WITH_DUET
        H proof{};
        native.apply(h.data(),proof.data(),x,growth::limit);
        check(result==proof,"native state");
#endif
        return result;
    }
    Scores score(const H& h) const {
        Scores z=base;
        ++stats.scores;
        for (int i=0;i<n;++i) {
            int d=signof(h[i]);
            for (int j=0;j<7;++j) z[j]+=vote[i][j]*d;
        }
#ifdef WITH_DUET
        Scores proof{};
        native.scores(h.data(),96,proof.data());
        for (int j=0;j<7;++j) proof[j]+=base[j];
        check(z==proof,"native scores");
#endif
        stats.ties+=std::count(z.begin(),z.end(),z[win(z)])>1;
        return z;
    }
    int choose(const H& h) const { return win(score(h)); }
    bool constant_winner() const {
        int always=win(base);
        int size=1;
        for (int i=0;i<n;++i) size*=3;
        for (int z=0;z<size;++z) {
            H h{};
            for (int i=0,k=z;i<n;++i,k/=3) h[i]=k%3-1;
            if (choose(h)!=always) return false;
        }
        return true;
    }
};

struct Offer {
    array<int,2> x{};
    H apply(const Circuit& a,const H& h) const {
        return a.step(a.step(h,x[0]),x[1]);
    }
};
constexpr array<int,2> stops{28,48};
struct Program {
    array<Offer,4> cues{};
    array<int,64> sequence{}, target{};
    array<int,2> delay{}, change{};
    array<array<int,4>,2> want{};
    void read(istream& stream) {
        for (auto& c:cues) stream>>c.x[0]>>c.x[1];
        for (int t=0;t<64;++t) {
            stream>>sequence[t]>>target[t];
            check(0<=sequence[t] && sequence[t]<4,"cue");
            check(target[t]==0 || target[t]==5,"target");
        }
        for (int j=0;j<2;++j) {
            stream>>delay[j]>>change[j];
            check(19<=delay[j] && delay[j]<=25,"delay");
            check(change[j]==16+20*j || change[j]==20+20*j,"change");
            for (int& v:want[j]) stream>>v;
        }
    }
    const Offer& tape(int t) const { return cues[sequence[t]]; }
    int correct(int b,int t) const { return b?5-target[t]:target[t]; }
};

H wait(const Circuit& a,H h,int delay) {
    for (int d=0;d<delay;++d) h=a.step(h,48);
    return h;
}

struct Arm {
    H start{};
    array<H,64> offered{};
    array<int,64> paid{}, actions{};
    array<H,2> before{}, after{};
    int post=16, last=8;
    void play(const Circuit& a,const Program& p,int b) {
        H h=start;
        for (int t=0;t<64;++t) {
            offered[t]=p.tape(t).apply(a,h);
            actions[t]=a.choose(offered[t]);
            paid[t]=payment(actions[t],p.correct(b,t));
            h=a.step(offered[t],paid[t]);
            for (int j=0;j<2;++j) if(t+1==stops[j]) {
                before[j]=h;
                h=wait(a,h,p.delay[j]);
                after[j]=h;
            }
        }
        for (int t:p.change) {
            post=min(post,int(std::count(paid.begin()+t,paid.begin()+t+16,84)));
            last=min(last,int(std::count(paid.begin()+t+8,paid.begin()+t+16,84)));
        }
    }
};

struct Probe {
    int raw{}, hidden{}, scores{}, joint{};
    Digits answers;
    bool operator==(const Probe&) const=default;
    int differences() const {
        int n=0;
        for (int k=0;k<4;++k) n+=answers[0][k]!=answers[1][k];
        return n;
    }
    string text(int d) const {
        return to_string(d)+":"+to_string(raw)+":"+to_string(hidden)+":"+
               to_string(scores)+":"+answers[0]+":"+answers[1]+":"+to_string(joint);
    }
};
Probe probe(const Circuit& a,const Program& p,const Pair& h,int j) {
    Probe z;
    z.raw=changed(h);
    for (int k=0;k<4;++k) {
        auto l=p.cues[k].apply(a,h[0]), r=p.cues[k].apply(a,h[1]);
        auto s=a.score(l), t=a.score(r);
        int x=win(s), y=win(t);
        z.hidden|=(l!=r)<<k;
        z.scores|=(s!=t)<<k;
        z.joint|=(x==p.want[j][k] && y==5-p.want[j][k])<<k;
        z.answers[0]+=char('0'+x);
        z.answers[1]+=char('0'+y);
    }
    return z;
}

struct Orbit {
    int transient{}, period{};
    string profile;
};
Orbit orbit(const Circuit& a,const Program& p,Pair current,int j,const Probe& actual) {
    // At most 2046 strict monotone two-step changes per row once parents alternate.
    array<Pair,2> old{};
    array<Probe,2> recent;
    string profile;
    for (int d=0;d<=4092*a.n+2;++d) {
        int k=d%2;
        if (d>=2 && current==old[k]) {
            int t=d-2;
            if (p.delay[j]>=t) check(recent[p.delay[j]%2]==actual,"periodic projection");
            return {t,current==old[1-k]?1:2,profile};
        }
        auto z=probe(a,p,current,j);
        if (d==p.delay[j]) check(z==actual,"direct projection");
        if (d<2 || z!=recent[k]) {
            if (d) profile+=';';
            profile+=z.text(d);
        }
        recent[k]=z;
        old[k]=current;
        for (auto& h:current) h=a.step(h,48);
    }
    throw runtime_error("two-step bound failed");
}

#include "projection.inc"
#include "partition.inc"

struct Hash {
    size_t operator()(const Pair& z) const {
        uint64_t h=14695981039346656037ull;
        for (auto& arm:z) for (int v:arm) h=(h^uint64_t(v+1023))*1099511628211ull;
        return size_t(h);
    }
};
struct Node {
    Pair h;
    int parent{}, depth{}, index{}, price{};
};
struct Search {
    string status;
    int depth{}, expanded{};
    string path;
};
Search search(const Circuit& a,const Program& p,const Pair& start,int budget,int kept=63) {
    if (!(changed(start)&kept)) return {"equal",0,0,""};
    if (a.constant_winner()) return {"constant",0,0,""};
    vector<Node> q{{start,-1}};
    unordered_set<Pair,Hash> seen{project(start,kept)};
    int head=0;
    while (head<int(q.size())) {
        int pos=head;
        Node v=q[pos]; // appending to q can reallocate
        if (head==budget) return {"open",v.depth+1,head,""};
        ++head;
        for (int k=0;k<4;++k) {
            H x=p.cues[k].apply(a,v.h[0]), y=p.cues[k].apply(a,v.h[1]);
            if (x==y) continue;
            int l=a.choose(x), r=a.choose(y);
            if (l!=r) {
                string path(1,char('0'+k));
                for (int z=pos;q[z].parent>=0;z=q[z].parent) {
                    const auto& node=q[z];
                    char f=node.price==12?'-':node.price==84?'+':'.';
                    path=char('0'+node.index)+(f+path);
                }
                check(int(path.size())==2*v.depth+1,"path length");
                return {"found",v.depth+1,head,path};
            }
            for (int f:{12,84,48}) {
                if ((l==0 || l==5)==(f==48)) continue;
                Pair z{a.step(x,f),a.step(y,f)};
                if ((changed(z)&kept) && seen.insert(project(z,kept)).second)
                    q.push_back(Node{z,pos,v.depth+1,k,f});
            }
        }
    }
    return {"closed",0,head,""};
}

#include "future.inc"

// Bit i in the result means that the subset with row mask i suffices.
// Include every successful subset. A smaller subset can work when a larger one fails.
Mask swaps(const Circuit& a,const Program& p,const Pair& base,int j,const Probe& truth) {
    if (!truth.differences()) return 0;
    int diff=changed(base);
    Mask successful=0;
    for (int m=0;m<=diff;++m) {
        if (m & ~diff) continue;
        Pair h=base;
        for (int i=0;i<a.n;++i) if(m&(1<<i)) swap(h[0][i],h[1][i]);
        for (auto& arm:h) arm=wait(a,arm,p.delay[j]);
        auto z=probe(a,p,h,j);
        if (!m) check(z==truth,"sham swap");
        if (z.answers[0]==truth.answers[1] && z.answers[1]==truth.answers[0])
            successful |= Mask(1)<<m;
    }
    check((successful&(Mask(1)<<diff)) && !(successful&1),"full swap control");
    return successful;
}

struct Intervention {
    Mask task{}, erased{}, clamp_change{}, loop_change{}, rerouted{};
    void run(const Circuit& a,const Program& p,const Arm& arm,int b,int j,
             const string& truth) {
        for (int t=0;t<stops[j];++t) {
            if (arm.paid[t]==48) continue;
            Mask bit=Mask(1)<<t;
            task|=bit;
            H frozen=a.step(arm.offered[t],96-arm.paid[t]), live=frozen;
            for (int k=t+1;k<=stops[j];++k) {
                if (k==28 || k==48) {
                    int d=p.delay[k==28?0:1];
                    frozen=wait(a,frozen,d);
                    live=wait(a,live,d);
                }
                if (k==stops[j]) break;
                frozen=a.step(p.tape(k).apply(a,frozen),arm.paid[k]);
                H u=p.tape(k).apply(a,live);
                int price=payment(a.choose(u),p.correct(b,k));
                if (price!=arm.paid[k]) rerouted|=bit;
                live=a.step(u,price);
            }
            if (frozen==arm.after[j]) erased|=bit;
            if (!(rerouted&bit)) check(frozen==live,"no payment difference");
            for (int k=0;k<4;++k) {
                if (a.choose(p.cues[k].apply(a,frozen))!=truth[k]-'0') clamp_change|=bit;
                if (a.choose(p.cues[k].apply(a,live))!=truth[k]-'0') loop_change|=bit;
            }
        }
        check(!(clamp_change & erased),"coalesced state changed winner");
        check(!((clamp_change^loop_change) & ~rerouted),"unexplained replay difference");
    }
    void write(ostream& os) const {
        os<<','<<task<<','<<erased<<','<<clamp_change<<','<<loop_change<<','<<rerouted;
    }
};

void member(istream& stream,ostream& os,int seed,int uid,int budget) {
    Circuit a;
    a.decode(stream);
    H h{}, past{};
    for (int i=0;i<a.n;++i) stream>>h[i];
    for (int i=0;i<a.n;++i) stream>>past[i];
    for (int k=0;k<7;++k) {
        int x=0;
        stream>>x;
        check(x>0 && x<=1023,"entry stream");
        past=a.step(past,x);
    }
    int winner=0;
    stream>>winner;
    check(h==past && a.choose(h)==winner,"entry replay");
    Program p;
    p.read(stream);
    array<int,9> archived{}, measured{};
    for (auto& z:archived) stream>>z;
    check(bool(stream),"truncated record");
    array<Arm,2> arms;
    for (int b=0;b<2;++b) {
        arms[b].start=h;
        arms[b].play(a,p,b);
        measured[5+b]=arms[b].post;
        measured[7+b]=arms[b].last;
    }
    for (int j=0;j<2;++j) {
        Pair pre{arms[0].before[j],arms[1].before[j]};
        Pair post{arms[0].after[j],arms[1].after[j]};
        auto actual=probe(a,p,post,j);
        measured[0]+=count(actual.hidden);
        measured[1]+=count(actual.scores);
        measured[2]+=actual.differences();
        measured[3+j]=count(actual.joint);
        auto profile=orbit(a,p,pre,j,actual);
        auto bfs=search(a,p,post,budget);
        check((bfs.status=="found" && bfs.depth==1)==bool(actual.differences()),
              "one-offer comparison");
        Mask swaps_ok=swaps(a,p,pre,j,actual);
        os<<seed<<','<<uid<<','<<j+1<<','<<p.delay[j]<<','
          <<profile.transient<<','<<profile.period<<','<<profile.profile<<','
          <<bfs.status<<','<<bfs.depth<<','<<bfs.expanded<<','<<bfs.path<<','<<swaps_ok;
        for (int b=0;b<2;++b) {
            Intervention w;
            w.run(a,p,arms[b],b,j,actual.answers[b]);
            w.write(os);
        }
        Search final_search=bfs;
        if (bfs.status=="open") {
            Projection proj(a,p,post);
            auto proof=search(a,p,post,65536,proj.retained);
            if (proof.status=="equal") proof.status=proj.retained?"same_projection":"cue_fixed";
            if (proof.status=="found") check(proof.depth>=bfs.depth,"raw depth lower bound");
            os<<','<<proj.aliases<<','<<proj.direct<<','<<proj.retained<<','
              <<proof.status<<','<<proof.depth<<','<<proof.expanded<<','<<proof.path;
            final_search=proof;
            if (proof.status=="open") {
                Partition closure(a,p,post,proj,actual.answers[0]);
                final_search.status=closure.label;
                os<<','<<closure.label<<','<<closure.prefix<<','<<closure.boxes<<','<<closure.expanded<<','<<closure.cap;
            } else os<<",,,,,";
        } else os<<",,,,,,,,,,,,";
        Matched(a,p,post,j,arms,final_search).write(os);
        os<<'\n';
    }
    check(measured==archived,"archived paired counts");
    ++stats.members;
}
int run(int argc,char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    check(argc==2,"expected BFS budget");
    int budget=stoi(argv[1]);
    check(budget>0 && budget<=100000,"state budget range");
    cout<<"seed,uid,gap,d,transient,period,profile,status,depth,expanded,path,swaps"
          ",task0,erased0,clamp0,loop0,rerouted0,task1,erased1,clamp1,loop1,rerouted1"
          ",aliases,direct,kept,refined,distance,visits,witness,closure,prefix,boxes,iterations,box_cap"
          ",observed_first0,AA,BA,observed_first1,BB,AB,earned_first,split_orders,total0,total1"
          ",min0,max0,min1,max1,minsum,maxsum,positive,negative\n";
    int seed,uid;
    while(cin>>seed>>uid) member(cin,cout,seed,uid,budget);
    check(cin.eof() && stats.members>0 && bool(cout),"empty, malformed or unwritable");
    cerr<<stats.members<<' '<<stats.updates<<' '<<stats.clips<<' '
        <<stats.scores<<' '<<stats.ties<<'\n';
    return 0;
}
} // namespace detached
#ifndef PROBE_TEST
int main(int argc,char** argv) {
    return detached::run(argc,argv);
}
#endif
