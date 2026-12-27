#pragma once
namespace ration {
struct Counts {
    long excess_ticks{},binding{},scarce{},replaced{},native_age{},age{},seats{};
    void emit() const {
        for (auto v:{excess_ticks,binding,scarce,replaced,native_age,age,seats})
            std::printf("%ld,",v);
    }
};
static struct Priority {
    Counts t;
    unsigned seed{};
    int mode{},active{};
    std::uint64_t tick{};
} r;
}
