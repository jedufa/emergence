// One continuous W32 trajectory. replay.py adds a read-only end-of-tick
// callback to a private copy of memory/cell.hpp when building this program.
#include "acquisition.hpp"
#include <bit>
#include <cstdio>
#include <sstream>
#include <type_traits>

namespace {
static_assert(n==2 && loci==22 && kCapacity==512 && kStateBytes==265472);
static_assert(std::endian::native==std::endian::little && sizeof(int)==4);
static_assert(sizeof(LifecycleEventRow)==48 &&
              std::has_unique_object_representations_v<LifecycleEventRow>);

int receiver(const Genes& genes) {
    auto d=differences(cfg,genes);
    assert(!d[0] || !d[1]);
    return d[0] ? 0 : d[1] ? 1 : -1;
}

int margin(const Genes& genes,int i) {
    return cfg.weight(genes.get(i))*(genes.get(out+5*n+i)-genes.get(out+i));
}

struct Episode : State {
    using Uid=std::uint64_t;
    FILE* tape;
    bool first_birth{},first_mutation{},first_delta{},first_oriented{},first_parent{};
    bool changed[2]{};
    int pending=-1,expected{};
    Uid subject{};
    std::ostringstream choice;

    Episode(unsigned seed,FILE* file) : State(seed,Env{1,1,1,96}), tape(file) {
        auto* policy=field<std::int8_t>(w.row,kPolicyAllelesOffset);
        auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
        assert(live()==256 && w.header()[kNextAbsoluteTick]==0);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            energy[j]=30;
            for (int h:{0,1}) {
                policy[policy_allele_index(h,5,j)]=64/8-16;
                assert(agents[j].g.copy[h]==Copy{} && agents[j].h==Hidden{});
            }
            express_genome(w.row,j);
        }
    }

    void write(const void* ptr,std::size_t count) const {
        if (std::fwrite(ptr,1,count,tape)!=count) throw std::runtime_error("short tape write");
    }

    void boundary() {
        // The entire initialized W32 byte row, then both gene copies, the
        // two hidden integers, and two census flags in each of the 512 slots.
        // Never hash struct padding, pointers, stale scratch or container capacity.
        write(w.row,sizeof w.row);
        for (const auto& a:agents) {
            for (const auto& copy:a.g.copy) write(copy.data(),loci);
            write(a.h.data(),2*sizeof(int));
            const std::uint8_t flags[]={a.born,a.bred};
            write(flags,sizeof flags);
        }
    }

    void mark(const char* label,Uid tick,int j,Uid child=0) {
        const auto& g=agents[j].g;
        int i=receiver(g);
        std::ostream& stream=child ? std::cout : choice;
        stream << "@," << label << ',' << tick << ',' << w.ids()[j] << ','
                  << child << ',' << w.positions()[j] << ',' << i;
        if (i<0) stream << ",,,,";
        else stream << ',' << cfg.weight(g.get(i)) << ',' << cfg.incoming(g,i,1-i)
                       << ',' << cfg.weight(g.get(1-i)) << ',' << margin(g,i);
        if (!child) return;  // Append choice details below.
        stream << ",,,,,,\n";
    }

    void birth(int j,const LifecycleEventRow& e,uint2 key,int rate) {
        const auto previous=m.mutations;
        State::birth(j,e,key,rate);
        const auto& g=agents[j].g;
        const int i=receiver(g);
        auto first=[&](bool& seen,const char* label,int slot) {
            if (!seen) mark(label,e.absolute_tick,slot,e.agent_id);
            seen=true;
        };
        first(first_birth,"birth",j);
        if (m.mutations!=previous) first(first_mutation,"mutation",j);
        if (i>=0) {
            first(first_delta,"delta",j);
            if (margin(g,i)>0) first(first_oriented,"oriented",j);
        }
        for (Uid id:{e.parent_a_id,e.parent_b_id}) {
            int p=by_id.at(id);
            if (receiver(agents[p].g)>=0) first(first_parent,"parent",p);
        }
    }

    // Only the next action is rescored. The alternative never enters the
    // kernel. Recreate the native post-site-update row and check the factual
    // action against the actual engine on the following tick.
    void next_choice(Uid tick,const Uid* ids,const int* sites,const int* old,
                     const int* intake) {
        const int phase=tick>=57600;
        if (changed[phase] || tick>=72000 || (phase && tick<57602)) return;
        auto* age=field<std::uint16_t>(w.row,kAgeOffset);
        auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
        alignas(64) std::uint8_t shadow[kStateBytes];
        bool ready=false;
        auto key=rng_tick_key(w.header(),tick);
        for (int j=0;j<kCapacity;++j) {
            if (sites[j]<0 || !w.alive(j) || w.ids()[j]!=ids[j] ||
                age[j]<2 || abs(intake[j])<=1) continue;
            const auto& a=agents[j];
            const int i=receiver(a.g), end=energy[j];
            if (i<0 || old[j]>cfg.bound || end>cfg.bound) continue;
            assert(end==old[j]+intake[j]-1);
            assert(a.h[i]==cfg.weight(a.g.get(i))*(end-old[j]));
            if (!ready) {
                std::memcpy(shadow,w.row,kStateBytes);
                ecology::diffuse(field<std::uint16_t>(shadow,kWasteOffset),4);
                for (int s=0;s<kSites;++s) (void)update_site(shadow,s,tick,key,mask,nullptr,false);
                ready=true;
            }
            auto act=[&](Hidden h) {
                int extra[kActions];
                cfg.scores(a.g,h,env.gain,extra);
                return controller_action(shadow,j,mask,key,0,extra);
            };
            const auto same=cfg.next(a.g,cfg.next(a.g,Hidden{},end),end);
            assert(same[i]==0 && same[1-i]==a.h[1-i]);
            const int actual=act(a.h), repeated=act(same);
            if ((actual==5)==(repeated==5)) continue;
            changed[phase]=true;
            mark(phase ? "hard_choice" : "source_choice",tick,j);
            choice << ',' << old[j] << ',' << end << ',' << intake[j]
                      << ',' << actual << ',' << repeated << ',';
            expected=actual;
            pending=j;
            subject=ids[j];
            return;
        }
    }

    void after(Uid tick,const Uid* ids,const int* sites,const int* old,
               const int* actions,const int* intake) {
        if (pending>=0) {
            assert(sites[pending]>=0 && ids[pending]==subject && actions[pending]==expected);
            std::cout << choice.str() << intake[pending] << '\n';
            choice.str("");
            pending=-1;
        }
        int count=0;
        for (const auto& e:w.events) if (e.event_kind) {
            assert(e.absolute_tick==tick && e.status==1 && !e.reserved);
            write(&e,sizeof e);
            ++count;
        }
        assert(w.count==count);
        next_choice(tick+1,ids,sites,old,intake);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=2 || !(std::cin>>seed)) return 2;
    auto* out=std::fopen(argv[1],"wbx");
    if (!out) return 3;
    auto z=std::make_unique<Episode>(seed,out);
    const WorldRisk landscape(seed,8);
    z->write(landscape.stamp,sizeof landscape.stamp);
    z->boundary();
    Run r(cfg);
    for (int k=1;k<=28;++k) {
        const bool hard=k>24;
        const auto label=(hard ? "hard" : "source")+std::to_string(hard ? k-24 : k);
        r.play(*z,landscape,hard ? 3600 : 2400,hard ? 384 : 144,8,60);
        report(seed,144,label,*z,r);
        z->boundary();
    }
    assert(z->pending<0);
    return std::fclose(out)==0 && std::cout.flush() ? 0 : 1;
}
