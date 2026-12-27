// Observe one intact bias trajectory without altering its state or random stream.
#include "../empty/trace.hpp"
#include <deque>
#include <fstream>
#include <utility>
using namespace launch;

namespace {
constexpr unsigned origin=3310814471u;
constexpr int early=160, duration=72000;

struct Life {
    int born{},dead{},site{},balance{},negative{},depth{};
    int parent[2]{},donor[2]{-1,-1},width[2]{},retained[2]{};
    bool ancestor{},selected{};
    Allele genes[2][length(6)]{};
};

struct Scores {
    int raw[kActions]{},base[kActions]{},parity[kActions]{};
    // Evaluate the packed policy with the experimental constant 1.
    void compute(const std::uint8_t* row,int j) {
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        auto u16=[&](int off){return int(field<std::uint16_t>(row,off)[site]);};
        auto u8=[&](int off){return int(field<std::uint8_t>(row,off)[site]);};
        const auto* occ=field<std::uint16_t>(row,kOccupancyOffset);
        const int x[kFeatures]={
            1,field<std::int16_t>(row,kEnergyOffset)[j]/8-16,
            field<std::int16_t>(row,kHealthOffset)[j]/4-16,
            u16(kResourceOffset)/4-16,u8(kWdlActiveOffset)*8-16,u8(kJungleOffset)-16,
            u16(kEedImpactOffset)/4-16,u16(kEedPendingOffset)/4-16,u16(kScentOffset)/4-16,
            u16(kWasteOffset)/4-16,field<std::uint16_t>(row,kAgeOffset)[j]/8-16,
            occ[(site+992)%1024]==kEmpty?16:-16,
            occ[(site&~31)+((site+1)&31)]==kEmpty?16:-16,
            (field<std::uint64_t>(row,kAgentIdOffset)[j]&1)?16:-16,
            (field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick]&1)?16:-16,
            u16(kResourceOffset)-u16(kEedImpactOffset)-8*u8(kTerrainOffset)};
        auto* p=field<std::int32_t>(row,kExpressedPolicyOffset);
        for (int k=0;k<kActions;++k) {
            for (int i=0;i<kFeatures;++i) {
                unsigned pack=p[expressed_policy_index(k,i/4,j)];
                int v=std::int8_t((pack>>(8*(i%4)))&255u);
                if (!i) raw[k]=v;
                if (i==14) parity[k]=v*clamp_i8(x[i]);
                base[k]+=v*clamp_i8(x[i]);
            }
        }
    }
};

struct Sample {
    int uid{},tick{},site{},before{},intake{},ending{},old{},actual{},alt{-1};
    Scores native;
    Values readings;
    int h[2][6]{},bonus[2][7]{};
};

void vector_json(std::ostream& out,const int* v,int n) {
    out << '[';
    for (int i=0;i<n;++i) out << (i?",":"") << v[i];
    out << ']';
}

struct Recorder : TraceBirth {
    const Habitat& env;
    std::ofstream rescores{"link.csv"};
    std::deque<Life> lives;
    ReadingCounts sampled[28]{};
    Sample pending[kCapacity],best[kCapacity];
    std::ofstream tape{"early.csv"},switches{"switches.csv"},alleles{"native.csv"};

    Recorder(Arena& z,const Habitat& h):TraceBirth(2),env(h),lives(257) {
        rescores << "end,uid,site,audited,previous_intake,mode,sign,readings,base,hidden,bonus,action\n";
        tape << "end,uid,site,before,action,intake,ending,rest_score,gather_score,rest_bias,gather_bias,rest_parity,gather_parity\n";
        switches << "end,uid,site,before,previous_intake,actual,alternate,same_uid,intake,u4,other_u4,sign_changes\n";
        alleles << "uid,feature,action,copy,parent,donor,prior,value\n";
        for (int j=0;j<kInitialPopulation;++j) {
            save(z,j,lives.at(z.w.ids()[j]));
            assert(!z.genes[j].size());
            native(z,j,nullptr,{});
        }
        prepare(z,0);
    }
    void save(Arena& z,int j,Life& r) {
        r.site=z.w.positions()[j];
        r.balance=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
        r.negative=field<std::int16_t>(z.w.row,kExpressedTraitOffset)[expressed_trait_index(0,j)]<0;
        r.depth=z.net[j].depth();
        for (int a:{0,1}) {
            const auto& g=z.genes[j].copy[a];
            r.width[a]=g.size;
            assert(g.size<=6 && int(g.bases.size())==length(g.size));
            std::copy(g.bases.begin(),g.bases.end(),r.genes[a]);
        }
    }
    // Distinguish the existing block-recombined W32 weights from the
    // extra whole-copy chromosomes. Decode the two relevant motor columns.
    void native(Arena& z,int j,const LifecycleEventRow* event,uint2 key) {
        const auto* p=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
        for (int f=0;f<16;++f) for (int k:{0,5}) for (int a:{0,1}) {
            int l=f*7+k;
            int value=p[policy_allele_index(a,l,j)];
            int prior=value,donor=-1,parent=0;
            if (event) {
                parent=int(a?event->parent_b_id:event->parent_a_id);
                unsigned bits=child_recombination_bits(key,event->agent_id,event->parent_a_id,
                                                       event->parent_b_id,l/8);
                donor=(bits>>a)&1u;
                prior=p[policy_allele_index(donor,l,z.by_id.at(parent))];
                auto m=child_mutation_draws(key,event->agent_id,l);
                unsigned x=a?m.y:m.x;
                int change=(x&65535u)<kMutationThresholdV2 ? ((x&65536u)?1:-1) : 0;
                assert(value==clamp_i8(prior+change));
            }
            alleles << z.w.ids()[j] << ',' << f << ',' << k << ',' << a << ',' << parent
                    << ',' << donor << ',' << prior << ',' << value << '\n';
        }
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        TraceBirth::birth(z,j,e,key);
        assert(e.agent_id==lives.size() && e.absolute_tick+1==z.w.header()[kNextAbsoluteTick]);
        auto& r=lives.emplace_back();
        save(z,j,r);
        r.born=int(e.absolute_tick+1);
        if (r.born<=early) native(z,j,&e,key);
        r.parent[0]=int(e.parent_a_id); r.parent[1]=int(e.parent_b_id);
        const unsigned bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int a:{0,1}) {
            r.donor[a]=(bits>>a)&1u;
            const auto& p=lives.at(r.parent[a]);
            assert(p.born<r.born && !p.dead && r.balance==30);
        }
    }

    // Retrospective only. These lifetimes and this edge were identified
    // after seeing the intact genealogy. Never write into a living agent.
    static bool extra(int t) {
        return (49926<=t && t<50063) || (71622<=t && t<duration);
    }

    void link_check(Arena& z,int j,const std::uint8_t* row,int t,uint2 key,const int* factual) {
        const auto id=z.w.ids()[j];
        if (id!=155667 && id!=155812 && id!=213309) return;
        ReadingCounts match{};
        inspect(z,env,j,row,key,factual,match,1);
        if (!match.probes) return;
        const auto& h=z.record[j];
        const auto& genome=z.genes[j];
        const int old=h.amounts[(h.age-1)%2];
        Scores native;
        native.compute(row,j);
        Pair copy=genome;
        static_assert(growth::link(4,1)==63);
        assert(genome.edge(4,1,false)==-1);
        for (int mode:{0,1,2}) {
            if (mode) for (int a:{0,1}) {
                auto& strand=copy.copy[a];
                if (strand.size>4) strand.bases[63]=mode==1 ? 0 : genome.copy[a].bases[63];
            }
            Circuit fresh;
            fresh.express(copy,false);
            assert(copy.edge(4,1,false)==(mode==1?0:-1));
            for (int side:{1,-1}) {
                const int replacement=h.back(1)+1-side*abs(old);
                int hidden[6]{},bonus[7],adj[7];
                h.replay(fresh,env.bound,hidden,128,2,replacement);
                fresh.scores(hidden,96,bonus);
                std::copy_n(bonus,7,adj);
                adjust_constant(row,j,1,adj);
                const int action=controller_action(row,j,memory::mask,key,0,adj);
                if (mode!=1 && old*side>0) {
                    assert(std::equal(adj,adj+7,factual));
                    assert(std::equal(z.net[j].h.begin(),z.net[j].h.end(),hidden));
                }
                rescores << t+1 << ',' << id << ',' << z.w.positions()[j] << ',' << (t%19==7)
                         << ',' << old << ',' << mode << ',' << side << ',';
                for (int k=std::min(h.age,fresh.size());k>0;--k)
                    rescores << (k==2?replacement:h.back(k)) << (k==1?",":" ");
                for (int k=0;k<7;++k) rescores << native.base[k] << (k==6?",":" ");
                for (int k=0;k<fresh.size();++k) rescores << hidden[k] << (k+1==fresh.size()?",":" ");
                for (int k=0;k<7;++k) rescores << bonus[k] << (k==6?",":" ");
                rescores << action << '\n';
            }
        }
        for (int a:{0,1}) assert(copy.copy[a].bases==genome.copy[a].bases);
    }

    // Reconstruct the impending decision on a private pre-action row.
    void prepare(Arena& z,int t) {
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        const auto key=rng_tick_key(z.w.header(),t);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,t,key,memory::mask,nullptr,false);
        auto& total=sampled[t<57600?t/2400:24+(t-57600)/3600];
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            int adj[7];
            net.scores(net.h.data(),96,adj);
            adjust_constant(row,j,1,adj);
            if (extra(t)) link_check(z,j,row,t,key,adj);
            long prior=total.favors+total.avoids;
            if (t%19==7) inspect(z,env,j,row,key,adj,total,1);
            const bool switched=total.favors+total.avoids!=prior;
            if (!switched && t>=early) continue;
            Sample s{};
            s.uid=int(z.w.ids()[j]); s.tick=t+1; s.site=z.w.positions()[j];
            s.before=field<std::int16_t>(row,kEnergyOffset)[j];
            s.actual=controller_action(row,j,memory::mask,key,0,adj);
            s.native.compute(row,j);
            std::copy(net.h.begin(),net.h.end(),s.h[0]);
            net.scores(s.h[0],96,s.bonus[0]);
            if (switched) {
                s.old=h.amounts[(h.age-1)%2];
                assert(h.back(2)+s.old-1==s.before && h.back(1)==s.before);
                for (int k=std::min(h.age,net.size());k>0;--k) s.readings.push_back(h.back(k));
                h.replay(net,1023,s.h[1],128,2,s.before+1+s.old);
                net.scores(s.h[1],96,s.bonus[1]);
                std::copy_n(s.bonus[1],7,adj);
                adjust_constant(row,j,1,adj);
                s.alt=controller_action(row,j,memory::mask,key,0,adj);
                assert((s.actual==5)!=(s.alt==5));
            }
            for (int b=0;b<=int(switched);++b) {
                int k=b?s.alt:s.actual;
                for (int a=0;a<7;++a)
                    assert(s.native.base[k]+s.bonus[b][k]>=s.native.base[a]+s.bonus[b][a]);
            }
            pending[j]=std::move(s);
        }
    }

    void after(Arena& z,std::uint64_t t) {
        for (int j=0;j<kCapacity;++j) {
            const auto& e=z.w.events[j];
            if (e.event_kind==1) {
                auto& r=lives.at(e.agent_id);
                assert(!r.dead && e.absolute_tick==t);
                r.dead=int(t+1);
            }
            auto& s=pending[j];
            if (s.tick!=int(t+1)) continue;
            const bool same=z.w.alive(j) && z.w.ids()[j]==unsigned(s.uid);
            if (same) {
                auto& h=z.record[j];
                assert(h.age==s.tick-lives[s.uid].born && h.sites[(h.age-1)%2]==s.site);
                s.intake=h.amounts[(h.age-1)%2];
                s.ending=h.back(1);
                assert(!s.intake || s.actual==5);
                if (t<early)
                    tape << s.tick << ',' << s.uid << ',' << s.site << ',' << s.before << ','
                         << s.actual << ',' << s.intake << ',' << s.ending << ','
                         << s.native.base[0]+s.bonus[0][0] << ',' << s.native.base[5]+s.bonus[0][5]
                         << ',' << s.native.raw[0] << ',' << s.native.raw[5] << ',' << s.native.parity[0]
                         << ',' << s.native.parity[5] << '\n';
            }
            if (s.alt<0) continue;
            int flips=0;
            for (int k=0;k<6;++k) flips+=sgn(s.h[0][k])!=sgn(s.h[1][k]);
            switches << s.tick << ',' << s.uid << ',' << s.site << ',' << s.before << ',' << s.old
                     << ',' << s.actual << ',' << s.alt << ',' << same << ',' << s.intake << ','
                     << s.h[0][4] << ',' << s.h[1][4] << ',' << flips << '\n';
            if (t>=68400 && same && s.old>1 && s.intake>0 && int(s.readings.size())==z.net[j].size())
                best[j]=s;
        }
        if (t+1<early || extra(int(t+1)) || (t+1<duration && (t+1)%19==7)) prepare(z,int(t+1));
    }

    void finish(Arena& z) {
        tape.close(); switches.close(); alleles.close(); rescores.close();
        assert(tape && switches && alleles && rescores && z.w.header()[kNextAbsoluteTick]==duration);
        int slot=-1;
        std::ofstream final_copy("terminal.csv");
        final_copy << "uid,a,b\n";
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            auto& r=lives.at(z.w.ids()[j]);
            final_copy << z.w.ids()[j];
            for (int a:{0,1}) {
                const auto& g=z.genes[j].copy[a];
                assert(g.size==r.width[a] && std::equal(g.bases.begin(),g.bases.end(),r.genes[a]));
                final_copy << ',';
                for (int k=0;k<length(g.size);++k) final_copy << (k?" ":"") << int(g.bases[k]);
            }
            final_copy << '\n';
            assert(!r.dead);
            r.ancestor=true;
            for (int a:{0,1}) r.retained[a]=r.width[a];
            const auto& s=best[j];
            if (unsigned(s.uid)!=z.w.ids()[j]) continue;
            if (slot<0 || best[slot].tick<s.tick ||
                (best[slot].tick==s.tick && best[slot].uid>s.uid)) slot=j;
        }
        final_copy.close();
        assert(slot>=0 && final_copy);
        const auto& s=best[slot];
        lives[s.uid].selected=true;
        for (int id=int(lives.size())-1;id>256;--id) {
            auto& r=lives[id];
            for (int a:{0,1}) {
                auto& p=lives[r.parent[a]];
                int h=r.donor[a];
                p.ancestor|=r.ancestor;
                p.selected|=r.selected;
                p.retained[h]=std::max(p.retained[h],std::min(r.retained[a],p.width[h]));
            }
        }
        std::ofstream file("lives.csv");
        file << "uid,born,dead,site,balance,negative,generation,a,b,donor0,donor1,w0,w1,depth,"
                "retained0,retained1,ancestor,selected\n";
        for (int i=1;i<int(lives.size());++i) {
            const auto& r=lives[i];
            file << i << ',' << r.born << ',' << r.dead << ',' << r.site << ',' << r.balance << ','
                 << r.negative << ',' << generation.at(i) << ',' << r.parent[0] << ',' << r.parent[1]
                 << ',' << r.donor[0] << ',' << r.donor[1] << ',' << r.width[0] << ',' << r.width[1]
                 << ',' << r.depth << ',' << r.retained[0] << ',' << r.retained[1] << ','
                 << r.ancestor << ',' << r.selected << '\n';
        }
        std::ofstream paths("copies.csv");
        paths << "side,uid,copy,loci,other_loci\n";
        for (int a:{0,1}) {
            int k=a;
            for (int id=s.uid;id;) {
                const auto& r=lives[id];
                paths << a << ',' << id << ',' << k << ',';
                for (int copy:{k,1-k}) {
                    if (copy!=k) paths << ',';
                    for (int i=0;i<length(r.width[copy]);++i)
                        paths << (i?" ":"") << int(r.genes[copy][i]);
                }
                paths << '\n';
                id=r.parent[k];
                k=r.donor[k];
            }
        }
        std::ofstream choice("choice.json");
        choice << "{\"uid\":" << s.uid << ",\"end\":" << s.tick << ",\"site\":" << s.site
               << ",\"previous_intake\":" << s.old << ",\"intake\":" << s.intake
               << ",\"ending\":" << s.ending << ",\"balances\":";
        vector_json(choice,s.readings.data(),int(s.readings.size()));
        choice << ",\"base\":"; vector_json(choice,s.native.base,7);
        for (int b:{0,1}) {
            choice << (b?",\"changed\":{":",\"actual\":{") << "\"action\":" << (b?s.alt:s.actual)
                   << ",\"h\":"; vector_json(choice,s.h[b],int(s.readings.size()));
            choice << ",\"bonus\":"; vector_json(choice,s.bonus[b],7);
            choice << '}';
        }
        choice << "}\n";
        file.close(); choice.close(); paths.close();
        assert(file && choice && paths);
    }
};
}

int main() {
    auto z=create(origin,bare,false,false,Rule{0,6,24,24,8,false,false,0});
    const Habitat env(origin,energy,1,1023,60);
    Recorder r(*z,env);
    Test test;
    test.inspect=true;
    test.constant=1;
    for (int i=0;i<28;++i) {
        const bool source=i<24;
        auto start=z->w.header()[kNextAbsoluteTick];
        auto q=play(*z,env,source?2400:3600,source?144:384,true,test,r);
        const auto& o=r.sampled[i];
        assert(q.checks==o.checks && q.probes==o.probes && q.different==o.different &&
               q.favors==o.favors && q.avoids==o.avoids && q.same==o.same && q.weak==o.weak);
        int empty=0,loci=0;
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            const auto& g=z->genes[j];
            empty+=g.size()==0;
            loci+=length(g.copy[0].size)+length(g.copy[1].size);
        }
        std::cout << origin << ",1," << (source?"source":"hard") << ',' << (source?i+1:i-23)
                  << ',' << start << ',' << r.first_unit << ',' << r.first_path << ','
                  << r.first_needed << ',' << r.born << ',' << r.empty_births << ',' << empty
                  << ',' << loci << ',' << r.first_tick << ',' << r.first_parent_birth << ',' << r.longest;
        q.emit();
    }
    r.finish(*z);
    return std::cout.flush()?0:1;
}
