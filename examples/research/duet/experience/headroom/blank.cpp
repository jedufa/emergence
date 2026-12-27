// Observe one survival-selected blank history. Neither the pedigree
// table nor the pre-shock interventions contribute to native scoring.
#define HEADROOM_SYNTHETIC
#include "lineage.cpp"
using namespace headroom;

namespace {
struct Transmission {
    unsigned parent;
    int side,old_size,width,resize,point,before,after;
};
struct Birth {
    unsigned tick;
    Transmission strand[2];
};
using Log=std::vector<Birth>;

struct Track : Budget {
    Log& log;
    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        Budget::birth(w,slot,e,key);
        const auto id=e.agent_id;
        if (id>=log.size()) log.resize(id+1);
        auto& step=log.at(id);
        assert(!step.tick && id>256 && id<=std::numeric_limits<unsigned>::max());
        step.tick=unsigned(w.w.header()[kNextAbsoluteTick]);
        const auto bits=counter_rng32(key,0x71cf02u,id,0,0);
        for (int side:{0,1}) {
            const auto pid=side ? e.parent_b_id : e.parent_a_id;
            const auto p=w.by_id.at(pid);
            const int src=(bits>>side)&1u;
            assert(pid<id && log.at(pid).tick<step.tick);
            const auto& original=w.genes[p].copy[src];
            const auto& result=w.genes[slot].copy[side];
            const int resize=counter_rng4x32(key,0x71d101u,id,side,0).x&1023u;
            const auto v=counter_rng4x32(key,0x71d440u,id,side,0);
            Transmission q{unsigned(pid),src,original.size,result.size,resize,-1,0,0};
            auto check=original;
            if ((v.x&1023u)<288u) {
                if (!check.size) q.point=-2;
                else {
                    q.point=address(key,id,side,length(check.size));
                    q.before=check.read(q.point);
                    q.after=clamp_int(q.before+((v.y&1u) ? 1 : -1),-3,3);
                    check.bases[q.point]=Allele(q.after);
                }
            }
            check.edit(q.width);
            assert(check.bases==result.bases);
            step.strand[side]=q;
        }
    }
};

void history(std::ostream& out,const Log& log,unsigned selected) {
    out<<"copy,child,tick,side,parent,source,previous,width,resize,point,before,after\n";
    for (int strand:{0,1}) {
        unsigned uid=selected;
        int side=strand;
        std::vector<std::pair<unsigned,int>> path;
        while (uid>256) {
            path.push_back({uid,side});
            const auto& step=log.at(uid).strand[side];
            uid=step.parent;
            side=step.side;
        }
        for (auto it=path.rbegin(); it!=path.rend(); ++it) {
            const auto [child,k]=*it;
            const auto& step=log.at(child);
            const auto& p=step.strand[k];
            out<<strand<<','<<child<<','<<step.tick<<','<<k<<','<<p.parent<<','<<p.side
               <<','<<p.old_size<<','<<p.width<<','<<p.resize<<','<<p.point<<','<<p.before
               <<','<<p.after<<'\n';
        }
    }
}

unsigned snapshot(Arena& z,std::ostream& out) {
    auto& w=z.w;
    const auto tick=w.header()[kNextAbsoluteTick];
    assert(tick==57600 && z.live());
    const auto key=rng_tick_key(w.header(),tick);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,w.row,kStateBytes);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int s=0; s<kSites; ++s) (void)update_site(row,s,tick,key,memory::mask,nullptr,false);
    out<<"uid,age,history,action,depth,strand0,tags0,strand1,tags1";
    for (int k=0; k<kActions; ++k) out<<",base"<<k;
    out<<",negative,positive\n";
    unsigned fallback=0,selected=0;
    for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
        const unsigned uid=unsigned(w.ids()[j]);
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        const auto base=native_scores(row,j,key);
        int score[kActions], val[128], actual=0;
        h.replay(net,limit,val,128);
        assert(std::equal(net.h.begin(),net.h.end(),val));
        net.scores(val,z.env.gain,score);
        const int action=controller_action(row,j,memory::mask,key,0,score);
        for (int k=0; k<std::min(12,h.age); ++k) actual|=int(h.back(k+1)>0)<<k;
        out<<uid<<','<<h.age<<','<<actual<<','<<action<<','<<net.depth();
        for (const auto& strand:z.genes[j].copy) {
            out<<',';
            for (auto v:strand.bases) out<<int(v+3);
            out<<',';
        }
        for (int v:base) out<<','<<v;
        int act[]={-1,-1};
        if (h.age>=12) {
            if (!fallback || uid<fallback) fallback=uid;
            for (int k:{0,1}) {
                h.replay(net,limit,val,128,7,2*k-1);
                net.scores(val,z.env.gain,score);
                act[k]=controller_action(row,j,memory::mask,key,0,score);
            }
            assert(act[int(h.back(7)>0)]==action);
            if (act[1]==5 && act[0]!=5 && (!selected || uid<selected)) selected=uid;
        }
        out<<','<<act[0]<<','<<act[1]<<'\n';
    }
    return selected ? selected : fallback;
}
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed)) return 2;
    std::ofstream out(argv[1]),ancestry(argv[2]);
    if (!out || !ancestry) return 2;
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,Rule{0,12,24,24,0,false,false,0},60,64);
    Log log(257);
    Test t;
    t.inspect=true;
    for (int i=1; i<=28; ++i) {
        const bool source=i<=24;
        const auto start=z->w.header()[kNextAbsoluteTick];
        Track budget{{Growth::blank},log};
        auto q=play(*z,env,source ? 2400 : 3600,source ? 336 : 768,true,t,budget);
        assert(!budget.linked && !budget.moved && !q.changes.point_changes);
        q.changes.point_changes=budget.changed;
        std::cout<<seed<<",blank,"<<(source ? "source" : "hard")<<','<<(source ? i : i-24)
                 <<','<<start<<','<<budget.proposals<<','<<budget.applied<<",0,0";
        q.emit();
        if (i==24) history(ancestry,log,snapshot(*z,out));
    }
    return std::cout.flush() && out.flush() && ancestry.flush() ? 0 : 1;
}
