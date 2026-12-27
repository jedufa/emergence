// Initializer and reporter used by both binaries. The CPU oracle runs the
// sequential kernel one tick at a time, independently of dispatch size.
#include "protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../../engine/perf/cuda_full_evolution_v2/native/serial_host_v1.hpp"
#undef EIEL_W32_DUET
#include <charconv>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

static_assert(kStateBytes==row_bytes);

std::vector<Case> read_cases() {
    std::vector<Case> cases;
    std::string line;
    while (std::getline(std::cin,line)) {
        if (line.size()>128 || cases.size()>=8192) throw std::invalid_argument("batch limit");
        Case c{};
        const char* p=line.data();
        const char* end=p+line.size();
        for (auto v:{&c.seed,&c.mode,&c.law,&c.intervention,&c.field,&c.prefix,&c.ticks}) {
            auto [next,ec]=std::from_chars(p,end,*v);
            if (ec!=std::errc{} || (v==&c.ticks ? next!=end : next==end || *next!=' '))
                throw std::invalid_argument("expected seven space-separated unsigned integers");
            p=next+(next!=end);
        }
        if (c.mode>2 || c.law>4 || c.intervention>4 || !c.prefix || c.prefix>57600 ||
            !c.ticks || c.ticks>14400 || (!cases.empty() &&
            (c.prefix!=cases[0].prefix || c.ticks!=cases[0].ticks)))
            throw std::invalid_argument("invalid case or mixed horizons");
        cases.push_back(c);
    }
    if (!std::cin.eof() || cases.empty()) throw std::invalid_argument("missing cases");
    return cases;
}

void make_row(Case c,std::uint8_t* row) {
    std::memset(row,0,row_bytes);
    const std::int64_t uid=1;
    initialize_kernel(row,row_bytes,&uid,c.seed,0,nullptr,0);
    auto* genes=field<std::int8_t>(row,kPolicyAllelesOffset);
    for (int j=0;j<kInitialPopulation;++j) {
        field<std::int16_t>(row,kEnergyOffset)[j]=30;
        const int family=j/2+(j%2 ? 128 : 0);
        for (int l=0;l<kPolicyLoci;++l) {
            const auto v=counter_rng32({c.seed,1u},0x71d2e2u,family,l,0);
            for (int a=0;a<2;++a)
                genes[policy_allele_index(a,l,j)]=l/kActions==14 ? 0 : int(v%5)-2;
        }
        express_genome(row,j);
    }
}

namespace {
using duet::Overlay;
constexpr auto mask=kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle;
void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
std::uint64_t digest(const void* ptr,std::size_t n,std::uint64_t h=14695981039346656037ull) {
    const auto* p=static_cast<const std::uint8_t*>(ptr);
    for (std::size_t i=0;i<n;++i) h=(h^p[i])*1099511628211ull;
    return h;
}

void write_result(const Case& c,const std::uint8_t* row,const Overlay& s) {
    const auto* h=field<std::uint64_t>(row,kHeaderOffset);
    const auto* flags=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* positions=field<std::uint16_t>(row,kPositionOffset);
    const auto* occupied=field<std::uint16_t>(row,kOccupancyOffset);
    unsigned alive=0,sites=0,width=0,deep=0,carriers=0,marks=0,removed=0;
    duet::Tally sum{};
    auto& q=sum.genetics;
    for (int j=0;j<kCapacity;++j) {
        const auto& t=s.tally[j];
        const auto& e=s.census[j];
        width+=e.width; deep+=e.deep; carriers+=bool(e.marks); marks+=e.marks; removed+=e.removed;
        sum.dev_decisions+=t.dev_decisions; sum.dev_paid+=t.dev_paid; sum.dev_births+=t.dev_births;
        sum.decisions+=t.decisions; sum.paid+=t.paid; sum.births+=t.births; sum.altered+=t.altered;
        const auto& g=t.genetics;
        q.additions+=g.additions; q.deletions+=g.deletions; q.point_changes+=g.point_changes;
        q.up_attempts+=g.up_attempts; q.down_attempts+=g.down_attempts;
        q.eligible+=g.eligible; q.populated+=g.populated; q.placed+=g.placed;
        q.inherited+=g.inherited; q.lost+=g.lost; q.joint+=g.joint;
        q.packet_eligible+=g.packet_eligible; q.switched+=g.switched; q.changed+=g.changed;
        q.loci+=g.loci; q.copies+=g.copies; q.mosaics+=g.mosaics;
        if (is_alive(flags,j)) {
            ++alive;
            require(positions[j]<kSites && occupied[positions[j]]==j,"occupancy mismatch");
            const auto& a=s.agent[j];
            require(a.genes.size()<=6 && a.net.size()==a.genes.size() &&
                    a.age==field<std::uint16_t>(row,kAgeOffset)[j],"invalid controller");
#ifdef DUET_REFERENCE
            mem::Net fresh;
            fresh.express(a.genes);
            a.replay(fresh.h,false);
            require(!std::memcmp(&a.net,&fresh,sizeof(fresh)),"memory replay mismatch");
#endif
        }
    }
    for (int i=0;i<kSites;++i) sites+=occupied[i]!=kEmpty;
    const auto tick=h[kNextAbsoluteTick];
    require(!h[kStatus] && tick==h[kTicksCompleted] && s.entry_tick<=c.prefix &&
            (!s.entry_active || s.entry_tick==c.prefix) && tick>=s.entry_tick &&
            tick<=s.entry_tick+c.ticks && (!alive || tick==c.prefix+c.ticks) &&
            (s.entry_active || tick==s.entry_tick),"invalid clock or kernel status");
    require(h[kActiveCount]==alive && alive==sites &&
            alive+h[kDeathCount]==kInitialPopulation+h[kBirthCount] &&
            h[kNextAgentId]==1+kInitialPopulation+h[kBirthCount] &&
            sum.dev_births+sum.births==h[kBirthCount] && h[kMutationCount]==s.mutations,
            "invalid population, descent or mutation totals");
    auto entry=digest(s.digest,sizeof(s.digest));
    auto terminal=digest(s.agent,sizeof(s.agent),digest(row,row_bytes));
    std::cout<<c.seed;
    for (unsigned v:{c.mode,c.law,c.intervention,c.field,c.prefix,c.ticks,s.entry_tick,
            sum.dev_decisions,sum.dev_births,sum.dev_paid,q.additions,q.deletions,q.point_changes,
            q.up_attempts,q.down_attempts,q.eligible,q.populated,q.placed,q.inherited,q.lost,
            s.entry_active,width,deep,carriers,marks,removed,alive,unsigned(tick-s.entry_tick),
            sum.decisions,sum.births,sum.paid,sum.altered,q.joint,q.packet_eligible,q.switched,
            q.changed,q.loci,q.copies,q.mosaics}) std::cout<<' '<<v;
    std::cout<<' '<<s.mutations<<' '<<entry<<' '<<terminal<<'\n';
}
} // namespace

void report(Case c,const std::uint8_t* row,const void* study,std::size_t bytes) {
    require(bytes==sizeof(Overlay),"host/device layout disagreement");
    Overlay copy;
    std::memcpy(&copy,study,bytes);
    require(!std::memcmp(&copy.item,&c,sizeof(c)),"case mismatch");
    write_result(c,row,copy);
}

#ifdef DUET_REFERENCE
namespace {
struct Serial {
    alignas(64) std::uint8_t scratch[kReferenceScratchBytes]{};
    LifecycleEventRow events[kEventRowsPerTick]{};
    std::int32_t count{};
    void advance(std::uint8_t* row,Overlay& s,int steps,bool dev) {
        auto* h=field<std::uint64_t>(row,kHeaderOffset);
        auto* energy=field<std::int16_t>(row,kEnergyOffset);
        auto* waste=field<std::uint16_t>(row,kWasteOffset);
        auto* flags=field<std::uint32_t>(row,kAliveWordsOffset);
        for (int t=0;t<steps && h[kActiveCount];++t) {
            const auto tick=h[kNextAbsoluteTick];
            const auto key=rng_tick_key(h,tick);
            std::uint16_t tmp[kSites];
            for (int i=0;i<kSites;++i) tmp[i]=duet::transport(waste,i);
            std::copy_n(tmp,kSites,waste);
            int adj[kCapacity*kActions],before[kCapacity],actions[kCapacity],intake[kCapacity];
            int bill=0,n=0;
            for (int j=0;j<kCapacity;++j) if (is_alive(flags,j)) {
                tmp[n++]=j;
                before[j]=energy[j];
                duet::scores(s,j,dev,adj+j*kActions);
                const int site=field<std::uint16_t>(row,kPositionOffset)[j];
                s.spoiled[site]=duet::spoiled(dev?s.item.seed:s.item.field,site,tick,dev?144:384);
                if (duet::owes(s,row,j,key)) {
                    if (dev) ++bill;
                    else { --energy[j]; ++s.tally[j].paid; }
                }
            }
            duet::pool(s,row,key,bill,tmp,n);
            const auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
            for (int j=0;j<kCapacity;++j) if (is_alive(flags,j)) {
                // Undo energy-feature quantization. GPU scores before paying.
                const int d=clamp_i8(before[j]/8-16)-clamp_i8(energy[j]/8-16);
                if (d) for (int k=0;k<kActions;++k)
                    adj[j*kActions+k]+=d*std::int8_t(unsigned(policy[expressed_policy_index(k,0,j)])>>8);
                auto& a=s.agent[j];
                a.sites[a.age%2]=field<std::uint16_t>(row,kPositionOffset)[j];
            }
            advance_reference_kernel(row,row_bytes,scratch,sizeof(scratch),events,kEventRowsPerTick,
                &count,1,dev?mask:mask&~kMutation,60,nullptr,s.spoiled,actions,adj,intake,&s);
            require(!h[kStatus] && h[kNextAbsoluteTick]==tick+1,"serial kernel failed");
            for (int j=0;j<kCapacity;++j) {
                if (events[kCapacity+j].event_kind==2) continue;
                auto& a=s.agent[j];
                if (is_alive(flags,j) || events[j].event_kind) a.amounts[a.age%2]=intake[j];
                duet::remember(s,row,j);
            }
        }
        // Unoccupied sites are not part of the controller or the report.
    }
};

void archive(const std::string& path,const std::uint8_t* row,const Overlay& s) {
    auto* fp=std::fopen(path.c_str(),"wbx");
    require(fp,"cannot create exclusive archive file");
    auto put=[&](const void* data,std::size_t n) {
        require(std::fwrite(data,1,n,fp)==n,"archive write failed");
    };
    auto integer=[&](int v){put(&v,4);};
    put(row,row_bytes);
    for (int j=0;j<kCapacity;++j) if (is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j)) {
        const auto& a=s.agent[j];
        for (const auto& strand:a.genes.copy) {
            integer(strand.size);
            put(strand.bases,mem::length(strand.size));
        }
        for (const auto& pair:a.genes.silent) for (auto v:pair) integer(v);
        put(a.net.h,4*a.net.size());
        integer(a.age);
        for (int i=1;i<=min(a.age,6);++i) integer(a.values[(a.age-i)%6]);
        for (int i=1;i<=min(a.age,2);++i) {
            integer(a.sites[(a.age-i)%2]);
            integer(a.amounts[(a.age-i)%2]);
        }
    }
    require(!std::fclose(fp),"archive close failed");
}
} // namespace

// Opaque entry points also let the cooperative host test skip a long prefix.
void serial_steps(std::uint8_t* row,void* raw,std::size_t bytes,int steps,bool dev) {
    require(bytes==sizeof(Overlay),"ABI");
    Overlay s;
    std::memcpy(&s,raw,bytes);
    Serial serial;
    serial.advance(row,s,steps,dev);
    std::memcpy(raw,&s,bytes);
}

#ifndef DUET_LANES
int main(int argc,char** argv) try {
    auto cases=read_cases();
    if (argc!=1 && !(argc==3 && std::string_view(argv[1])=="--archive" && cases.size()==1))
        throw std::invalid_argument("usage: reference [--archive fresh-prefix]");
    alignas(64) std::uint8_t row[row_bytes];
    for (auto c:cases) {
        make_row(c,row);
        Overlay s{};
        s.item=c;
        Serial serial;
        serial.advance(row,s,c.prefix,true);
        if (argc==3) archive(std::string(argv[2])+".entry",row,s);
        for (int i=0;i<kThreads;++i) s.digest[i]=duet::digest_lane(row,s,i);
        for (int j=0;j<kCapacity;++j) duet::branch(row,s,j);
        serial.advance(row,s,c.ticks,false);
        if (argc==3) archive(std::string(argv[2])+".end",row,s);
        report(c,row,&s,sizeof(s));
    }
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
#endif
#endif
