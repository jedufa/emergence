#if !defined(STREAM_ALLELES) || !defined(STREAM_WEATHER)
#error Final runner requires STREAM_ALLELES and STREAM_WEATHER
#endif
// VRAM-bounded Duet scheduler. The frontier is a dense prefix of the pool.
// GPU initialization, all scientific transitions and interventions run on
// device. The host verifies, schedules, and preserves input order.
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <tuple>
#include "../protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu"
#undef EIEL_W32_DUET
#include "../dispatch.hpp"
#include "advance.cuh"
using duet::Overlay;

namespace {
static_assert(row_bytes == kStateBytes);
static_assert(std::is_trivially_copyable_v<Overlay>);
static_assert(row_bytes + sizeof(Overlay) + sizeof(std::int32_t) <= 512 * 1024,
              "canonical row and overlay exceed the launch ABI allowance");

struct DeviceError : std::runtime_error {
    cudaError_t code;
    DeviceError(cudaError_t result, const char* operation)
        : std::runtime_error(std::string(operation) + " failed: " +
                             cudaGetErrorString(result)), code(result) {}
};

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) throw DeviceError(result, operation);
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)), "allocate device buffer");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }

    void upload(std::size_t offset, const T* source, std::size_t count) {
        check(cudaMemcpy(data + offset, source, count * sizeof(T), cudaMemcpyHostToDevice),
              "upload initial state");
    }
    void download(std::size_t offset, T* dest, std::size_t count) const {
        check(cudaMemcpy(dest, data + offset, count * sizeof(T), cudaMemcpyDeviceToHost),
              "read final state");
    }
};

int parse_k(int argc, char** argv) {
    if (argc == 1) return 8;
    if (argc != 3 || std::string_view(argv[1]) != "--k")
        throw std::invalid_argument("usage: runner [--k 1..64] < plan.txt");
    int k = 0;
    const std::string_view text(argv[2]);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), k);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        k < 1 || k > 64)
        throw std::invalid_argument("expected an integer K in [1,64]");
    return k;
}


#include "../sprint/prefix.cuh"

}

#include "../stream/pool.cuh"
namespace {
constexpr std::size_t slot_bytes=per_lane+sizeof(Workspace);
constexpr std::size_t mib=1ull<<20;
constexpr std::size_t reserve=768*mib;

std::size_t budget() {
    const char* text=std::getenv("DUET_STREAM_BUDGET_MIB");
    if (!text) return 768*mib;
    unsigned amount=0;
    const auto* end=text+std::strlen(text);
    const auto r=std::from_chars(text,end,amount);
    if (r.ec!=std::errc{} || r.ptr!=end || !amount || amount>65536)
        throw std::invalid_argument("invalid explicit MiB budget");
    return std::size_t(amount)*mib;
}

struct Boundary {
    cudaEvent_t event{};
    Boundary() { check(cudaEventCreate(&event),"create device clock"); }
    Boundary(const Boundary&)=delete;
    ~Boundary() { cudaEventDestroy(event); }
    void record() { check(cudaEventRecord(event),"mark device time"); }
};

// Query the compiled kernel against this device's actual resource limits.
// These are predicted resident blocks, distinct from achieved occupancy.
struct Stats {
    int dev_blocks=0,challenge_blocks=0,sm_count=0,threads_per_sm=0;
    void occupancy() {
        int device=0;
        check(cudaGetDevice(&device),"identify device");
        check(cudaDeviceGetAttribute(&sm_count,cudaDevAttrMultiProcessorCount,device),"count SMs");
        check(cudaDeviceGetAttribute(&threads_per_sm,cudaDevAttrMaxThreadsPerMultiProcessor,device),"SM capacity");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&dev_blocks,sprint_advance<true>,kThreads,0),
              "development occupancy");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&challenge_blocks,sprint_advance<false>,kThreads,0),
              "challenge occupancy");
        if (dev_blocks<1 || challenge_blocks<1) throw std::runtime_error("invalid kernel residency");
    }

    double dev_ms=0,challenge_ms=0;
    std::size_t available=0,bytes=0,lanes=0,pools=0,windows=0,launches=0,swaps=0;
    std::size_t roots=0,extinct=0,skipped=0,readbacks=0;
    std::uint64_t ticks=0,blocks=0,retired=0,generated=0;
    std::size_t weather_bytes=0;
    void save() const {
        const auto* path=std::getenv("DUET_STREAM_STATS");
        if (!path) return;
        std::ofstream out(path);
        out << "{\"executed_ticks\":" << ticks << ",\"peak_explicit_bytes\":" << bytes
            << ",\"available_bytes\":" << available << ",\"reserve_bytes\":" << reserve
            << ",\"per_slot_extra_bytes\":" << sizeof(Workspace)
            << ",\"sm_count\":" << sm_count << ",\"threads_per_sm\":" << threads_per_sm
            << ",\"threads_per_block\":" << kThreads << ",\"development_blocks_per_sm\":" << dev_blocks
            << ",\"challenge_blocks_per_sm\":" << challenge_blocks
            << ",\"pools\":" << pools << ",\"launches\":" << launches
            << ",\"development_ms\":" << dev_ms << ",\"challenge_ms\":" << challenge_ms
            << ",\"generated_seed_ticks\":" << generated << ",\"weather_bytes\":" << weather_bytes
            << ",\"pool_slots\":" << lanes << ",\"development_roots\":" << roots
            << ",\"challenge_windows\":" << windows << ",\"extinct_roots\":" << extinct
            << ",\"extinct_siblings\":" << skipped << ",\"terminal_readbacks\":" << readbacks
            << ",\"slot_exchanges\":" << swaps << ",\"transition_blocks\":" << blocks
            << ",\"retired_transition_blocks\":" << retired << "}\n";
        if (!out.flush()) throw std::runtime_error("cannot save stream counters");
    }
};

struct Layout {
    unsigned slots,groups=0,steps=0;
    std::size_t bytes() const {
        return std::size_t(slots)*(slot_bytes+sizeof(WeatherIndex))
            + sizeof(std::uint16_t)*groups*kSites*steps;
    }
};

Layout fit(std::size_t bytes,unsigned wanted,unsigned k,const std::vector<Case>& cases) {
    // At most one packet per distinct origin, and never more packets
    // than resident worlds. Solve for the larger feasible pool in the
    // two linear regions of the min(slots,origins) allocation.
    std::map<unsigned,bool> origins;
    for (const auto& c:cases) origins[c.seed]=true;
    const auto lane=slot_bytes+sizeof(WeatherIndex);
    const auto packet=sizeof(std::uint16_t)*kSites*k;
    const auto all=origins.size()*packet;
    const auto capacity=std::max(bytes/(lane+packet),bytes>all ? (bytes-all)/lane : 0);
    const unsigned n=unsigned(std::min<std::size_t>(wanted,capacity));
    return {n,unsigned(std::min<std::size_t>(n,origins.size())),k};
}

struct Pool {
    Stats& stats;
    Boundary begin,end;
    DeviceBuffer<std::uint8_t> states;
    DeviceBuffer<Overlay> studies;
    DeviceBuffer<Workspace> work;
    DeviceBuffer<Copy> plan;
    DeviceBuffer<Summary> summaries;
    DeviceBuffer<Exchange> exchanges;
    DeviceBuffer<std::int64_t> uid,controls;
    DeviceBuffer<WeatherIndex> mapping;
    DeviceBuffer<std::uint16_t> packets;
    unsigned capacity;
    explicit Pool(Layout shape,Stats& s)
        : stats(s),states(std::size_t(shape.slots)*row_bytes),studies(shape.slots),work(shape.slots),plan(shape.slots),
          summaries(shape.slots),exchanges(shape.slots),uid(shape.slots),
          controls(shape.slots*kScienceWorldControlWidthV1)
          ,mapping(shape.slots),packets(std::size_t(shape.groups)*kSites*shape.steps),
          capacity(shape.groups)
    {
        stats.lanes=shape.slots;
        stats.bytes=shape.bytes();
        stats.weather_bytes=shape.bytes()-shape.slots*slot_bytes;
    }
    unsigned group_seeds(const std::vector<unsigned>& order,unsigned width,
                         const std::vector<unsigned>& seeds) {
        std::map<unsigned,unsigned> groups;
        std::vector<WeatherIndex> index(width);
        for (unsigned j=0;j<width;++j) {
            const unsigned seed=seeds.at(order[j]);
            const auto group=groups.emplace(seed,groups.size()).first->second;
            index[j].group=group;
            index[group].seed=seed;
        }
        if (groups.size()>capacity) throw std::runtime_error("weather capacity exceeded");
        mapping.upload(0,index.data(),width);
        return unsigned(groups.size());
    }
    void launched(const char* label) {
        check(cudaGetLastError(),label);
        ++stats.launches;
    }

    void founders(const std::vector<Copy>& jobs) {
        const unsigned n=jobs.size();
        stats.roots+=n;
        ++stats.pools;
        plan.upload(0,jobs.data(),n);
        check(cudaMemset(states.data,0,std::size_t(n)*row_bytes),"zero rows");
        check(cudaMemset(studies.data,0,n*sizeof(Overlay)),"zero overlays");
        prepare_keys<<<n,kThreads>>>(plan.data,uid.data,controls.data);
        launched("prepare per-world keys");
        initialize_kernel<<<n,kThreads>>>(states.data,row_bytes,uid.data,0,0,
                                         controls.data,kScienceWorldControlWidthV1);
        launched("initialize native rows");
        finish_founders<<<n,kThreads>>>(states.data,studies.data,plan.data);
        launched("install Duet policies");
    }

    void fork(unsigned base,unsigned n) {
        if (!n) return;
        fork_worlds<<<n,kThreads>>>(states.data+std::size_t(base)*row_bytes,studies.data+base);
        launched("fork Duet cases");
    }

    void copy_live(unsigned roots,const std::vector<Copy>& jobs) {
        const unsigned n=jobs.size();
        plan.upload(0,jobs.data(),n);
        expand<<<n,kThreads>>>(states.data,studies.data,plan.data,roots);
        launched("clone live challenges");
        ++stats.windows;
        fork(roots,n);
    }

    // Only the active prefix of this range gets further launches. Retired
    // rows stay in the suffix until the canonical layout is restored.
    template<bool Developing>
    unsigned advance(unsigned base,std::vector<unsigned>& order,unsigned prefix,
                     unsigned length,unsigned k,const std::vector<unsigned>& seeds) {
        auto* rows=states.data+std::size_t(base)*row_bytes;
        auto* overlay=studies.data+base;
        const unsigned n=order.size(),start=Developing ? 0 : prefix;
        allele_layout<true><<<n,kThreads>>>(rows);
        launched("tile native alleles");
        unsigned width=n,done=0,cut=1024;
        std::vector<Summary> meta(n);
        unsigned groups=0,previous_width=0;
        // Time transition launches (including generation of their draws),
        // excluding transposition, index uploads, partition,
        // digest and transfers. Both marks are complete after the read below.
        bool mark=true;
        while (width && done<length) {
            if (width!=previous_width) {
                groups=group_seeds(order,width,seeds);
                previous_width=width;
            }
            if (mark) begin.record();
            mark=false;
            const unsigned steps=std::min(length-done,k);
            forecast<<<groups*steps,kThreads>>>(packets.data,mapping.data,start+done,steps);
            launched("prepare shared site draws");
            stats.generated+=std::uint64_t(groups)*steps;
            sprint_advance<Developing><<<width,kThreads>>>(rows,overlay,steps,
                packets.data,mapping.data,start+done,work.data);
            launched("advance live lanes");
            stats.blocks+=width;
            stats.retired+=n-width;
            done+=steps;
            if (done<cut && done<length) continue;
            // Keep K's original boundaries. Read only the clocks, active
            // counts and error bits at exponentially spaced milestones.
            end.record();
            mark=true;
            cut*=2;
            summarize<<<(width+kThreads-1)/kThreads,kThreads>>>(rows,summaries.data,width);
            launched("check life and clock");
            summaries.download(0,meta.data(),width);
            float ms=0;
            check(cudaEventElapsedTime(&ms,begin.event,end.event),"read device time");
            (Developing ? stats.dev_ms : stats.challenge_ms)+=ms;
            unsigned live=0;
            for (unsigned j=0;j<width;++j) {
                const auto& m=meta[j];
                if (m.status || m.tick<=start || m.tick>start+done ||
                    (m.active && m.tick!=start+done))
                    throw std::runtime_error("invalid clock or kernel status in pool");
                live+=m.active!=0;
                if (!m.active || done==length) stats.ticks+=m.tick-start;
            }
            if (live<width && (Developing || done<length)) {
                std::vector<Exchange> pairs;
                unsigned high=live;
                for (unsigned low=0;low<live;++low) if (!meta[low].active) {
                    while (high<width && !meta[high].active) ++high;
                    if (high==width) throw std::runtime_error("inconsistent live partition");
                    pairs.push_back({low,high});
                    std::swap(order[low],order[high++]);
                }
                if (!pairs.empty()) {
                    stats.swaps+=pairs.size();
                    exchanges.upload(0,pairs.data(),pairs.size());
                    compact<<<unsigned(pairs.size()),kThreads>>>(rows,overlay,exchanges.data);
                    launched("retire extinct lanes");
                }
            }
            width=live;
        }
        if (!width) stats.retired+=std::uint64_t(n)*((length-done+k-1)/k);
        allele_layout<false><<<n,kThreads>>>(rows);
        launched("restore canonical allele layout");
        return width;
    }

    template<typename Report>
    void read(unsigned base,unsigned n,Report emit) {
        if (!n) return;
        const unsigned slab=std::min(64u,n);
        std::vector<std::uint8_t> rows(slab*row_bytes);
        std::vector<Overlay> overlays(slab);
        for (unsigned i=0;i<n;i+=slab) {
            const auto count=std::min(n-i,slab);
            states.download(std::size_t(base+i)*row_bytes,rows.data(),count*row_bytes);
            studies.download(base+i,overlays.data(),count);
            for (unsigned j=0;j<count;++j) emit(i+j,rows.data()+j*row_bytes,overlays[j]);
        }
        stats.readbacks+=n;
    }
};

// A dead development cannot enter any challenge. The reporter first
// verifies one complete, forked row, including entry and final fingerprints.
// Only the seven input fields vary across its siblings.
std::string dead_case(const Case& c,const std::string& checked) {
    std::size_t p=0;
    for (int i=0;i<7;++i) {
        p=checked.find(' ',p);
        if (p==std::string::npos) throw std::runtime_error("invalid terminal row");
        ++p;
    }
    std::ostringstream line;
    line<<c.seed<<' '<<c.mode<<' '<<c.law<<' '<<c.intervention<<' '<<c.field
        <<' '<<c.prefix<<' '<<c.ticks<<' '<<checked.substr(p);
    return line.str();
}

void batch(const std::vector<Case>& cases,int k) {
    const auto count=unsigned(cases.size());
    const unsigned prefix=cases.front().prefix,challenge=cases.front().ticks;
    Schedule schedule(cases);
    const unsigned roots=count-schedule.copies.size();
    std::vector<std::vector<unsigned>> family(roots);
    for (unsigned j=0;j<count;++j) {
        const unsigned r=j<roots ? j : schedule.copies[j-roots].src;
        family[r].push_back(schedule.order[j]);
    }
    Stats stats;
    stats.occupancy();
    std::size_t total=0;
    check(cudaMemGetInfo(&stats.available,&total),"query free device memory");
    const auto bytes=std::min(budget(),stats.available>reserve ? stats.available-reserve : 0);
    const auto shape=fit(bytes,count+roots,k,cases);
    const auto slots=shape.slots;
    if (shape.bytes()>bytes) throw std::runtime_error("invalid pool budget");
    if (slots<2) throw DeviceError(cudaErrorMemoryAllocation,"insufficient VRAM after reserve");
    Pool pool(shape,stats);
    std::vector<unsigned> root_seeds(roots),case_seeds(count);
    for (unsigned j=0;j<count;++j) case_seeds[j]=cases[j].seed;
    for (unsigned j=0;j<roots;++j) root_seeds[j]=case_seeds[family[j].front()];
    std::size_t remaining=0;
    check(cudaMemGetInfo(&remaining,&total),"check remaining device memory");
    if (remaining<reserve) throw DeviceError(cudaErrorMemoryAllocation,"VRAM reserve");
    const unsigned limit=std::min(slots-1,slots-slots/4);
    std::vector<std::string> results(count);
    for (unsigned base=0;base<roots;base+=limit) {
        const unsigned n=std::min(roots-base,limit);
        std::vector<Copy> seeds;
        std::vector<unsigned> order;
        for (unsigned r=base;r<base+n;++r) {
            seeds.push_back({0,cases[family[r].front()]});
            order.push_back(r);
        }
        pool.founders(seeds);
        const auto live=pool.advance<true>(0,order,prefix,prefix,k,root_seeds);
        // Keep the live prefix pristine. Complete each dead family before
        // lending any of those retired slots to the challenge windows.
        stats.extinct+=n-live;
        pool.fork(live,n-live);
        pool.read(live,n-live,[&](unsigned i,const std::uint8_t* row,const Overlay& study) {
            const auto& group=family[order[live+i]];
            if (study.entry_active)
                throw std::runtime_error("live row in extinct partition");
            const auto first=group.front();
            results[first]=checked_row(cases[first],row,study);
            for (auto index:group) if (index!=first) {
                results[index]=dead_case(cases[index],results[first]);
                ++stats.skipped;
            }
        });
        std::vector<unsigned> requests;
        std::vector<Copy> jobs;
        for (unsigned i=0;i<live;++i) {
            for (auto index:family[order[i]]) {
                requests.push_back(index);
                jobs.push_back({i,cases[index]});
            }
        }
        const unsigned room=slots-live;
        // Balance the windows so the last live challenge does not get
        // stranded in a nearly empty grid when room divides poorly.
        for (unsigned from=0;from<jobs.size();) {
            const unsigned left=jobs.size()-from;
            const unsigned windows=(left+room-1)/room;
            const unsigned take=(left+windows-1)/windows;
            std::vector<Copy> window(jobs.begin()+from,jobs.begin()+from+take);
            std::vector<unsigned> indices(requests.begin()+from,requests.begin()+from+take);
            pool.copy_live(live,window);
            pool.advance<false>(live,indices,prefix,challenge,k,case_seeds);
            pool.read(live,take,[&](unsigned j,const std::uint8_t* row,const Overlay& study) {
                const auto index=indices[j];
                if (!study.entry_active) throw std::runtime_error("extinct root in live window");
                results[index]=checked_row(cases[index],row,study);
            });
            from+=take;
        }
    }
    check(cudaDeviceSynchronize(),"finalize Duet pool");
    if (stats.readbacks+stats.skipped!=count ||
        std::any_of(results.begin(),results.end(),[](const auto& r){ return r.empty(); }))
        throw std::runtime_error("missing output rows");
    stats.save();
    for (const auto& line:results) std::cout<<line;
    if (!std::cout.flush()) throw std::runtime_error("cannot write terminal rows");
}
}
int main(int argc,char** argv) {
    try {
        const int k=parse_k(argc,argv);
        batch(read_cases(),k);
        return 0;
    } catch (const DeviceError& e) {
        std::cerr << "CUDA: " << e.what() << '\n';
        // Allocation failures are retryable at smaller widths. Any other
        // failure invalidates the batch and must be investigated.
        return e.code == cudaErrorMemoryAllocation ? 75 : 1;
    } catch (const std::exception& e) {
        std::cerr << "runner: " << e.what() << '\n';
        return 1;
    }
}
