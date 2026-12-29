// Included only in a temporary serial CPU build. One world at a time.
// The side data are outside the native row and are never copied to a child.
#ifndef EIEL_W32_SERIAL_HOST
#error "Readout fixture requires the serial CPU host"
#endif
constexpr bool clamp_row(unsigned mode, unsigned age, bool seen) {
    return mode==1 ? !seen : mode==2 ? seen : mode==3 ? age<2 : false;
}
static_assert(!clamp_row(0,0,false) && !clamp_row(0,1,true));
static_assert(clamp_row(1,8,false) && !clamp_row(1,1,true));
static_assert(!clamp_row(2,8,false) && clamp_row(2,1,true));
static_assert(clamp_row(3,1,true) && !clamp_row(3,2,false));

struct ReadoutHistory {
    std::uint64_t uid;
    unsigned age;
    bool seen, returned;
};
enum ObservationIndex {
    invalid, births_seen, started, decisions, before_receipt, signed_meals,
    ever_signed, returned, restricted, nonzero_bypassed, n_measures
};

struct ReadoutStudy {
    unsigned mode;
    ReadoutHistory lives[kCapacity];
    std::uint64_t counts[n_measures];

    void newborn(int slot, std::uint64_t uid) {
        lives[slot]={uid,0,false,false};
        ++counts[births_seen];
    }
    bool begin(int slot, std::uint64_t uid, unsigned arm, unsigned before) {
        const auto& h=lives[slot];
        counts[invalid]+=h.uid!=uid || (!h.age && before!=0);
        const bool block=arm==masked || clamp_row(mode,h.age,h.seen);
        counts[restricted]+=block;
        counts[nonzero_bypassed]+=block && before!=0;
        return block;
    }
    void end(int slot, int feedback) {
        auto& h=lives[slot];
        counts[started]+=h.age==0;
        ++counts[decisions];
        counts[before_receipt]+=!h.seen;
        if(h.seen && !h.returned) {
            ++counts[returned];
            h.returned=true;
        }
        if(feedback) {
            ++counts[signed_meals];
            counts[ever_signed]+=!h.seen;
            h.seen=true;
        }
        ++h.age;
    }
};
static ReadoutStudy gate;
extern "C" void gate_init(unsigned mode) {
    gate=ReadoutStudy{};
    gate.mode=mode;
    for(int j=0;j<kInitialPopulation;++j) gate.lives[j].uid=j+1;
}
extern "C" unsigned gate_count(std::uint64_t* out) {
    if(out) for(unsigned i=0;i<n_measures;++i) out[i]=gate.counts[i];
    return n_measures;
}
extern "C" int gate_selftest() {
    for(unsigned mode=0;mode<4;++mode) for(int outcome:{-1,1}) {
        gate_init(mode);
        if(gate.begin(0,1,active,0)!=(mode==1||mode==3)) return 1;
        gate.end(0,0);
        if(gate.begin(0,1,active,3)!=(mode==1||mode==3)) return 2;
        gate.end(0,outcome);
        if(gate.begin(0,1,active,2)!=(mode==2)) return 3;
        gate.end(0,0);
        gate.newborn(0,257);
        if(gate.begin(0,257,active,0)!=(mode==1||mode==3)) return 4;
        gate.end(0,0);
        if(gate.counts[before_receipt]!=3 || gate.counts[returned]!=1 ||
           gate.counts[ever_signed]!=1 || gate.counts[invalid]) return 5;
    }
    return 0;
}
