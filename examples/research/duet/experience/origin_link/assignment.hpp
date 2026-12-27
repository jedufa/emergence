#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>

namespace allocation {
struct Bin {
    long groups{},mixed{},gathers{},changed{},bad_before{},bad_after{},before{},after{};
    long available{},numerator{};
};
struct Record {
    bool check{};
    int votes[7]{},group{},intake{},value{},observed{};
    std::uint64_t rank{},uid{};
};
struct Panel {
    bool active=false,shuffle=false;
    Record r[512]{};
    Bin bins[513]{};
    long decisions{},aligned{},pairable{};
    void save(std::FILE* out,unsigned seed,unsigned field) const {
        for (int i=0;i<=512;++i) {
            const auto& b=bins[i];
            if (i && !b.groups) continue;
            std::fprintf(out,"%u,%u,%d,%d",seed,field,int(shuffle),i);
            for (auto v:{decisions,aligned,pairable,b.groups,b.mixed,b.gathers,b.changed,
                         b.bad_before,b.bad_after,b.before,b.after,b.available,b.numerator})
                std::fprintf(out,",%ld",v);
            std::fputc('\n',out);
        }
        assert(!std::ferror(out) && std::fflush(out)==0);
    }
};
static Panel study;
}
