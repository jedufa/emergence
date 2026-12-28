// Included inside the private runner namespace, also used in cooperative replay.
#pragma once
// Unique developments occupy [0,roots). All destinations are outside
// that range, so no block reads data that any other block can overwrite.
// The next launch is the first allowed to modify a representative.
struct Copy {
    unsigned src;
    Case item;
};
__global__ void expand(std::uint8_t* rows,Overlay* studies,const Copy* plan,unsigned roots) {
    const unsigned dst=roots+blockIdx.x;
    const auto src=plan[blockIdx.x].src;
    auto* out=rows+std::size_t(dst)*row_bytes;
    const auto* in=rows+std::size_t(src)*row_bytes;
    auto* b=reinterpret_cast<unsigned char*>(studies+dst);
    const auto* a=reinterpret_cast<const unsigned char*>(studies+src);
    static_assert(row_bytes%8==0 && sizeof(Overlay)%8==0);
    for (unsigned j=8*threadIdx.x;j<row_bytes;j+=8*kThreads)
        memcpy(out+j,in+j,8);
    for (unsigned j=8*threadIdx.x;j<sizeof(Overlay);j+=8*kThreads)
        memcpy(b+j,a+j,8);
    __syncthreads();
    if (!threadIdx.x) studies[dst].item=plan[blockIdx.x].item;
}

struct Schedule {
    std::vector<unsigned> order;
    std::vector<Copy> copies;

    explicit Schedule(const std::vector<Case>& cases) {
        std::map<std::tuple<unsigned,unsigned,unsigned>,unsigned> roots;
        std::vector<unsigned> rest;
        for (unsigned i=0;i<cases.size();++i) {
            const auto& c=cases[i];
#ifndef SPRINT_NO_SHARE
            const auto inserted=roots.emplace(std::make_tuple(c.seed,c.mode,c.prefix),order.size());
            if (!inserted.second) {
                rest.push_back(i);
                copies.push_back({inserted.first->second,c});
                continue;
            }
#endif
            order.push_back(i);
        }
        order.insert(order.end(),rest.begin(),rest.end());
    }
};

// The frozen reporter checks and prints a single case. Buffer just the text
// so lane packing never changes the requested order of the output rows.
std::string checked_row(Case c,const std::uint8_t* bytes,const Overlay& study) {
    std::ostringstream stream;
    auto* saved=std::cout.rdbuf(stream.rdbuf());
    try {
        report(c,bytes,&study,sizeof(study));
        if (!std::cout) throw std::runtime_error("row formatting failed");
    } catch (...) {
        std::cout.rdbuf(saved);
        throw;
    }
    std::cout.rdbuf(saved);
    return stream.str();
}
