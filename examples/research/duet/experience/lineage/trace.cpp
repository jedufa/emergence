// Replay the untouched growth model. Reuse its window snapshot and counters.
#define main archived_growth_main
#include "study.cpp"
#undef main
#include <deque>
#include <fstream>
#include <utility>

namespace {
constexpr unsigned origin=2118258660;
constexpr int first_window=68400, finish_tick=72000;

struct Record {
    int tick=-1, parent[2]{}, donor[2]{-1,-1}, negative{};
    int width[2]{};
    Allele alleles[2][length(6)]{};
};

struct Decision {
    int uid{}, tick{}, site{}, age{}, previous{}, intake{}, ending{};
    Values balances, features, weights;
    int action[2]{}, state[2][6]{}, bonus[2][kActions]{};
};

// Decode the ordinary packed policy and evaluate with the W32 features.
// All features and the action key stay fixed across the two score calls.
void decode_policy(Decision& d,const std::uint8_t* row,int j) {
    auto site=d.site;
    auto u16=[&](int off){return int(field<std::uint16_t>(row,off)[site]);};
    auto u8=[&](int off){return int(field<std::uint8_t>(row,off)[site]);};
    auto* occ=field<std::uint16_t>(row,kOccupancyOffset);
    d.features={
        32,field<std::int16_t>(row,kEnergyOffset)[j]/8-16,
        field<std::int16_t>(row,kHealthOffset)[j]/4-16,
        u16(kResourceOffset)/4-16,u8(kWdlActiveOffset)*8-16,u8(kJungleOffset)-16,
        u16(kEedImpactOffset)/4-16,u16(kEedPendingOffset)/4-16,u16(kScentOffset)/4-16,
        u16(kWasteOffset)/4-16,field<std::uint16_t>(row,kAgeOffset)[j]/8-16,
        occ[(site+992)%1024]==kEmpty?16:-16,
        occ[(site&~31)+((site+1)&31)]==kEmpty?16:-16,
        (d.uid&1)?16:-16,(d.tick&1)?16:-16,
        u16(kResourceOffset)-u16(kEedImpactOffset)-8*u8(kTerrainOffset)};
    for (auto& f:d.features) f=clamp_i8(f);
    const auto* packed=field<std::int32_t>(row,kExpressedPolicyOffset);
    const auto* raw=field<std::int8_t>(row,kPolicyAllelesOffset);
    for (int k=0;k<kActions;++k) for (int i=0;i<kFeatures;++i) {
        const int locus=i*kActions+k;
        int w=(int(raw[policy_allele_index(0,locus,j)])+int(raw[policy_allele_index(1,locus,j)]))/2;
        unsigned p=packed[expressed_policy_index(k,i/4,j)];
        assert(((p>>(8*(i%4)))&255u)==unsigned(w&255));
        d.weights.push_back(w);
    }
}

template<class T> void array(std::ostream& out,const T* start,int count) {
    out << '[';
    for (int i=0;i<count;++i) out << (i?",":"") << int(start[i]);
    out << ']';
}

struct LineageAudit {
    const Habitat& env;
    std::deque<Record> book;
    Decision pending[kCapacity], chosen[kCapacity];
    int first_uid{},first_side{};

    explicit LineageAudit(Arena& z,const Habitat& h):env(h),book(kInitialPopulation+1) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            auto& r=book.at(z.w.ids()[j]);
            save(z,j,r);
            for (auto& s:z.genes[j].copy) assert(s.size==1 && s.bases==std::vector<Allele>(10,0));
        }
    }

    void save(Arena& z,int j,Record& r) {
        assert(!r.width[0]);
        r.negative=field<std::int16_t>(z.w.row,kExpressedTraitOffset)[expressed_trait_index(0,j)]<0;
        for (int a:{0,1}) {
            const auto& s=z.genes[j].copy[a];
            r.width[a]=s.size;
            assert(s.size<=6 && int(s.bases.size())==length(s.size));
            std::copy(s.bases.begin(),s.bases.end(),r.alleles[a]);
        }
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        auto id=e.agent_id;
        assert(z.w.ids()[j]==id && e.absolute_tick+1==z.w.header()[kNextAbsoluteTick]);
        if (book.size()<=id) book.resize(id+1);
        auto& r=book[id];
        save(z,j,r);
        r.tick=int(e.absolute_tick);
        r.parent[0]=int(e.parent_a_id);
        r.parent[1]=int(e.parent_b_id);
        assert(book.at(r.parent[0]).negative!=book.at(r.parent[1]).negative);
        unsigned bits=counter_rng32(key,0x71cf02u,id,0,0);
        for (int a:{0,1}) {
            r.donor[a]=(bits>>a)&1u;
            const auto& p=book.at(r.parent[a]);
            assert(p.tick<r.tick && p.width[r.donor[a]]>0);
            if (r.width[a]>p.width[r.donor[a]] && (!first_uid || int(id)<first_uid)) {
                first_uid=int(id);
                first_side=a;
            }
        }
    }

    // From the preceding boundary, rebuild only the upcoming audited shadow.
    // The science observer already checks its factual action against the actual kernel.
    void prepare(Arena& z,int tick) {
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        const auto key=rng_tick_key(z.w.header(),tick);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            auto& net=z.net[j];
            auto& h=z.record[j];
            if (net.size()<3 || h.age<net.size() || h.amounts[h.age%2]<=1) continue;
            int factual[kActions];
            net.scores(net.h.data(),z.env.gain,factual);
            ReadingCounts q{};
            inspect(z,env,j,row,key,factual,q);
            if (!q.favors) continue;
            Decision d{};
            d.uid=int(z.w.ids()[j]); d.tick=tick; d.site=z.w.positions()[j]; d.age=h.age;
            d.previous=h.amounts[h.age%2];
            for (int lag=net.size();lag>0;--lag) d.balances.push_back(h.back(lag));
            assert(h.back(1)==field<std::int16_t>(row,kEnergyOffset)[j]);
            for (int b:{0,1}) {
                int replacement=h.back(2)+1+(b?1:-1)*d.previous;
                h.replay(net,env.bound,d.state[b],128,3,replacement);
                net.scores(d.state[b],z.env.gain,d.bonus[b]);
                d.action[b]=controller_action(row,j,memory::mask,key,0,d.bonus[b]);
            }
            assert(d.action[0]==5 && d.action[1]!=5);
            assert(std::equal(net.h.begin(),net.h.end(),d.state[0]));
            decode_policy(d,row,j);
            pending[j]=std::move(d);
        }
    }

    void after(Arena& z,std::uint64_t t) {
        if (t+1<first_window) return;
        if (t%19==7) for (int j=0;j<kCapacity;++j) {
            auto& d=pending[j];
            if (t!=unsigned(d.tick) || !z.w.alive(j) || z.w.ids()[j]!=unsigned(d.uid)) continue;
            const auto& h=z.record[j];
            assert(h.age==d.age+1 && h.sites[d.age%2]==d.site);
            d.intake=h.amounts[d.age%2];
            d.ending=h.back(1);
            if (d.intake>0) chosen[j]=std::move(d);
        }
        if (t+1<finish_tick && (t+1)%19==7) prepare(z,int(t+1));
    }

    void finish(Arena& z) {
        assert(z.w.header()[kNextAbsoluteTick]==finish_tick && book.size()==z.w.header()[kNextAgentId]);
        int slot=-1;
        for (int j=0;j<kCapacity;++j) {
            const auto& d=chosen[j];
            if (!d.uid || !z.w.alive(j) || z.w.ids()[j]!=unsigned(d.uid)) continue;
            if (slot<0 || d.tick>chosen[slot].tick ||
                (d.tick==chosen[slot].tick && d.uid<chosen[slot].uid)) slot=j;
        }
        assert(slot>=0 && first_uid);
        auto& d=chosen[slot];
        const auto& first=book[first_uid];
        int n=z.net[slot].size();
        assert(int(d.balances.size())==n && d.tick==book.at(d.uid).tick+1+d.age);
        std::ofstream out("decision.json");
        out << "{\"seed\":" << origin << ",\"uid\":" << d.uid << ",\"slot\":" << slot
            << ",\"site\":" << d.site << ",\"tick\":" << d.tick << ",\"age\":" << d.age
            << ",\"previous_intake\":" << d.previous << ",\"intake\":" << d.intake
            << ",\"ending\":" << d.ending << ",\"first_growth\":{\"uid\":" << first_uid
            << ",\"tick\":" << first.tick << ",\"side\":" << first_side
            << ",\"parent\":" << first.parent[first_side] << ",\"donor\":" << first.donor[first_side]
            << "},\"balances\":";
        array(out,d.balances.data(),n);
        out << ",\"features\":"; array(out,d.features.data(),kFeatures);
        out << ",\"weights\":"; array(out,d.weights.data(),kFeatures*kActions);
        for (int b:{0,1}) {
            out << (b?",\"changed\":{":",\"actual\":{") << "\"action\":" << d.action[b] << ",\"h\":";
            array(out,d.state[b],n);
            out << ",\"bonus\":"; array(out,d.bonus[b],kActions);
            out << '}';
        }
        out << "}\n";
        out.close();
        assert(out);
        std::ofstream path("paths.csv");
        path << "terminal,step,tick,uid,copy,negative,parent,donor,other,width,loci\n";
        for (int side:{0,1}) {
            std::vector<std::pair<int,int>> line;
            for (int uid=d.uid,a=side;uid;) {
                const auto& r=book.at(uid);
                line.emplace_back(uid,a);
                uid=r.parent[a];
                a=r.donor[a];
            }
            std::reverse(line.begin(),line.end());
            int step=0;
            for (auto [uid,a]:line) {
                const auto& r=book.at(uid);
                path << side << ',' << step++ << ',' << r.tick << ',' << uid << ',' << a << ','
                     << r.negative << ',' << r.parent[a] << ',' << r.donor[a] << ','
                     << r.parent[1-a] << ',' << r.width[a] << ',';
                for (int i=0;i<length(r.width[a]);++i) path << (i?" ":"") << int(r.alleles[a][i]);
                path << '\n';
            }
            auto& copy=z.genes[slot].copy[side];
            assert(std::equal(copy.bases.begin(),copy.bases.end(),book.at(d.uid).alleles[side]));
        }
        path.close();
        assert(path);
    }
};
}

int main() {
    const Habitat env(origin,interleaved,2,1023,60);
    auto z=std::make_unique<Arena>(origin,Rule{1,6,24,24,8,false,false},60,64);
    LineageAudit observer(*z,env);
    Test intact;
    intact.inspect=true;
    for (int i=0;i<28;++i) {
        bool source=i<24;
        auto start=z->w.header()[kNextAbsoluteTick];
        auto c=play(*z,env,source?2400:3600,source?144:384,true,intact,observer);
        std::cout << origin << ",alternating,grow," << (source?"source":"hard") << ','
                  << (source?i+1:i-23) << ',' << start << ",6,3";
        Snap(*z).emit();
        c.emit();
    }
    observer.finish(*z);
    return std::cout.flush() ? 0 : 1;
}
