// Final negative certificate on previously open cases. For every offer,
// verify the candidate winner on an inductive union of interval boxes.
struct Partition {
    using Box=Projection::Box;
    struct Cell { Box h; bool queued; };
    int prefix{}, boxes{}, expanded{}, cap{65536};
    string label;
    static Box step(const Projection& p,const Box& h,int x) {
        Box z{};
        for (int i=0;i<6;++i) z[i]=Projection::image(p.rule[i],h,x,x);
        return z;
    }
    static bool wins(const Circuit& a,const Projection& p,const Box& h,int k) {
        // Minimum of seven pairwise differences on a Cartesian sign enclosure.
        for (int j=0;j<7;++j) if (k!=j) {
            int v=a.base[k]-a.base[j];
            for (int i=0;i<6;++i) {
                int w=p.vote[i][k]-p.vote[i][j];
                v+=w*signof(w<0?h[i].hi:h[i].lo);
            }
            if (v<0 || (!v && j<k)) return false;
        }
        return true;
    }
    bool prove(const Circuit& a,const Program& prog,const Pair& start,
               const Projection& p,const string& wanted,int r) {
        prefix=r;
        boxes=expanded=0;
        unordered_map<uint64_t,int> ids;
        vector<Cell> cells;
        vector<int> q;
        bool over=false;
        auto insert=[&](const Box& h) {
            if (over) return;
            uint64_t key=0;
            for (int i=0,t=0;i<6 && t<r;++i) if(p.active&(1<<i)) {
                check(h[i].lo==h[i].hi,"exact triangular prefix");
                key=key*2047+uint64_t(h[i].lo+1023);
                ++t;
            }
            auto [it,created]=ids.emplace(key,int(cells.size()));
            int id=it->second;
            if (created) {
                if (boxes>=cap) {over=true; return;}
                cells.push_back({h,true});
                q.push_back(id);
                ++boxes;
            } else {
                auto& cell=cells[id];
                bool grew=false;
                for (int j=0;j<6;++j) {
                    auto& x=cell.h[j];
                    if (h[j].lo<x.lo) { x.lo=h[j].lo; grew=true; }
                    if (h[j].hi>x.hi) { x.hi=h[j].hi; grew=true; }
                }
                if (grew && !cell.queued) {
                    cell.queued=true;
                    q.push_back(id);
                }
            }
        };
        for (auto& arm:start) {
            Box h{};
            for (int i=0;i<6;++i) if (p.active&(1<<i)) h[i]={arm[i],arm[i]};
            insert(h);
        }
        while (expanded<int(q.size())) {
            if (expanded>=500000 || over) return false;
            int id=q[expanded++];
            Box h=cells[id].h;
            cells[id].queued=false;
            for (int j=0;j<4;++j) {
                auto x=prog.cues[j].x;
                auto u=step(p,step(p,h,x[0]),x[1]);
                int k=wanted[j]-'0';
                if (!wins(a,p,u,k)) return false;
                if (k==0 || k==5) {
                    insert(step(p,u,12));
                    insert(step(p,u,84));
                } else insert(step(p,u,48));
            }
        }
        if (over) return false;
        check(boxes<=cap,"partition size");
        return true;
    }
    Partition(const Circuit& a,const Program& prog,const Pair& start,
              const Projection& p,const string& wanted) {
        for (int r=1;r<=min(3,count(p.active));++r) {
            if (prove(a,prog,start,p,wanted,r)) {
                label="inductive";
                return;
            }
        }
        cap=131072;
        label=prove(a,prog,start,p,wanted,2)?"inductive":"open";
    }
};
