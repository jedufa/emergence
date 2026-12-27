// Read-only inheritance tags and exact private choice tables for one origin.
#include "operator.hpp"
#include <fstream>
using namespace headroom;
using std::string;

namespace {
struct Tag {
    int from,to;
    std::uint64_t child;
    int tick,side;
};

using Tags=std::vector<Tag>;
struct Record {
    Tags links[kCapacity][2];
    long additions{};
};

struct Watch : Budget {
    Record& log;
    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        const long before=linked;
        Budget::birth(w,slot,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto tick=int(w.w.header()[kNextAbsoluteTick]);
        int appended=0;
        for (int side:{0,1}) {
            const auto parent=side ? e.parent_b_id : e.parent_a_id;
            const auto p=w.by_id.at(parent);
            const int source=(bits>>side)&1u;
            const Strand& old=w.genes[p].copy[source];
            const Strand& now=w.genes[slot].copy[side];
            assert(p!=slot && w.w.ids()[p]==parent);
            auto& out=log.links[slot][side];
            out.clear();
            for (const auto& t:log.links[p][source]) {
                const int address=link(t.to,t.from);
                assert(old.read(address)==1 && t.tick<tick);
                // Only one ±1 point proposal per strand. Any change at
                // this address would move it away from +1. A deletion
                // removes its address. No old link can gain a new tag.
                if (now.read(address)==1) out.push_back(t);
            }
            if (now.size>old.size) {
                for (int i=0; i<old.size; ++i) {
                    const int v=now.read(link(old.size,i));
                    if (!v) continue;
                    assert(v==1);
                    out.push_back({i,old.size,e.agent_id,tick,side});
                    ++appended;
                }
            }
        }
        assert(appended==linked-before);
        log.additions+=appended;
    }
};

// Read native score differences through two-action comparisons. With
// deterministic ties action zero wins exactly at the crossover point.
// The absolute native score is bounded by 16*128*128.
std::array<int,kActions> native_scores(std::uint8_t* row,int j,uint2 key) {
    static_assert(!(memory::mask & kRandomTies));
    std::array<int,kActions> score{};
    for (int k=1; k<kActions; ++k) {
        auto compare=[&](int threshold) {
            int v[kActions];
            std::fill_n(v,kActions,-(1<<22));
            v[0]=threshold;
            v[k]=0;
            const auto winner=controller_action(row,j,memory::mask,key,0,v);
            assert(winner==0 || winner==k);
            return winner==0;
        };
        int lo=-(1<<20),hi=1<<20;
        while (hi-lo>1) {
            const int mid=lo+(hi-lo)/2;
            if (compare(mid)) hi=mid;
            else lo=mid;
        }
        assert(compare(hi) && !compare(hi-1));
        score[k]=hi;
    }
    return score;
}

Pair intervene(Pair pair,const Tags* tags,int mode) {
    if (!mode) return pair;
    for (int side:{0,1}) {
        auto& s=pair.copy[side];
        bool tagged[length(12)]{};
        for (const Tag& t:tags[side]) {
            int k=link(t.to,t.from);
            assert(!tagged[k] && s.read(k)==1);
            tagged[k]=true;
        }
        for (int i=0; i<s.size; ++i) for (int j=0; j<i; ++j) {
            const int k=link(i,j);
            if ((mode==1)==tagged[k]) s.bases[k]=0;
        }
    }
    return pair;
}

void census(Arena& z,const Record& log,std::ostream& out,std::ostream& choices) {
    auto& w=z.w;
    const auto tick=w.header()[kNextAbsoluteTick];
    assert(tick==57600 || !z.live());
    const auto key=rng_tick_key(w.header(),tick);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,w.row,kStateBytes);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int s=0; s<kSites; ++s) (void)update_site(row,s,tick,key,memory::mask,nullptr,false);
    out<<"uid,age,history,action,depth,strand0,tags0,strand1,tags1";
    for (int k=0; k<kActions; ++k) out<<",base"<<k;
    out<<'\n';
    for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
        const auto& original=z.net[j];
        const auto& h=z.record[j];
        const auto& pair=z.genes[j];
        const auto* tags=log.links[j];
        const auto base=native_scores(row,j,key);
        int score[kActions], val[128], factual=0;
        h.replay(original,limit,val,128);
        assert(std::equal(original.h.begin(),original.h.end(),val));
        original.scores(val,z.env.gain,score);
        const int action=controller_action(row,j,memory::mask,key,0,score);
        for (int k=0; k<std::min(12,h.age); ++k) {
            assert(abs(h.back(k+1))==1);
            factual|=int(h.back(k+1)>0)<<k;
        }
        out<<w.ids()[j]<<','<<h.age<<','<<factual<<','<<action<<','<<original.depth();
        for (int side:{0,1}) {
            out<<',';
            for (auto v:pair.copy[side].bases) out<<int(v+3);
            out<<',';
            bool first=true;
            for (const auto& t:tags[side]) {
                if (!first) out<<'/';
                first=false;
                out<<t.from<<':'<<t.to<<':'<<t.child<<':'<<t.tick<<':'<<t.side;
            }
        }
        for (int v:base) out<<','<<v;
        out<<'\n';
        if (h.age<12) continue;
        for (int mode:{0,1,2}) {
            Circuit net;
            net.express(intervene(pair,tags,mode),false);
            char table[4096];
            for (int x=0; x<4096; ++x) {
                int state[2][12]{};
                for (int k=11; k>=0; --k)
                    net.apply(state[(k+1)%2],state[k%2],(x&(1<<k)) ? 1 : -1);
                net.scores(state[0],z.env.gain,score);
                const int winner=controller_action(row,j,memory::mask,key,0,score);
                if (!mode && x==factual) {
                    assert(std::equal(original.h.begin(),original.h.end(),state[0]));
                    assert(action==winner);
                }
                for (int k=0; k<kActions; ++k)
                    assert(score[winner]+base[winner]>=score[k]+base[k]+int(k<winner));
                table[x]=char(winner);
            }
            choices.write(table,sizeof(table));
        }
    }
}
}

#ifndef HEADROOM_SYNTHETIC
int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed)) return 2;
    std::ofstream out(argv[1]),choices(argv[2],std::ios::binary);
    if (!out || !choices) return 2;
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,Rule{0,12,24,24,0,false,false,0},60,64);
    Record record;
    Test t;
    t.inspect=true;
    for (int i=1; i<=28; ++i) {
        const bool source=i<=24;
        const auto start=z->w.header()[kNextAbsoluteTick];
        Watch budget{{Growth::move},record};
        const auto before=record.additions;
        auto q=play(*z,env,source ? 2400 : 3600,source ? 336 : 768,true,t,budget);
        assert(budget.extended==q.changes.additions && !q.changes.point_changes);
        assert(record.additions-before==budget.moved && budget.moved==budget.linked);
        q.changes.point_changes=budget.changed;
        std::cout<<seed<<",move,"<<(source ? "source" : "hard")<<','<<(source ? i : i-24)
                 <<','<<start<<','<<budget.proposals<<','<<budget.applied<<','<<budget.linked<<','<<budget.moved;
        q.emit();
        if (i==24) census(*z,record,out,choices);
    }
    return std::cout.flush() && out.flush() && choices.flush() ? 0 : 1;
}
#endif
