// Temporary serial diagnostic only. A row changes the readout, never the state update.
#ifndef EIEL_W32_SERIAL_HOST
#error "Fixed rows require a serial host"
#endif
struct LockHistory {
    std::uint64_t uid;
    unsigned age, blind, shared, first, next;
    bool seen, returned;
};
enum LockIndex {
    invalid, births_seen, started, decisions, before_receipt, signed_meals, ever_signed, returned,
    first_harvest_match, first_next_match, later_harvest_matches, differing_address,
    spoiled_first, row0, row1, row2, row3, row4, row5, row6, row7, n_measures
};

inline unsigned independent_row(unsigned origin, std::uint64_t uid) {
    auto number=counter_rng32({origin,1u},0xd2f17e01u,uid,0,0);
    return 1+((std::uint64_t(number)*7)>>32);
}

struct FixedStudy {
    unsigned mode;
    LockHistory lives[kCapacity];
    std::uint64_t counts[n_measures];

    void newborn(int slot, std::uint64_t uid) {
        lives[slot]={uid};
        ++counts[births_seen];
    }
    unsigned begin(int slot, std::uint64_t uid, unsigned origin, unsigned before) {
        auto& h=lives[slot];
        counts[invalid]+=h.uid!=uid || (!h.age && before!=0);
        if(!h.age) {
            // Fixed before the very first decision, regardless of food or genotype.
            h.blind=independent_row(origin,uid);
            h.shared=independent_row(origin,0);
            ++counts[started];
        }
        ++counts[decisions];
        ++h.age;
        if(!h.seen) {
            ++counts[before_receipt];
            return before;
        }
        const unsigned choices[]={before,0,h.first,h.next,h.blind,h.shared};
        const unsigned pick=choices[mode];
        counts[later_harvest_matches]+=pick==h.first;
        counts[differing_address]+=pick!=before;
        if(!h.returned) {
            ++counts[returned];
            ++counts[row0+pick];
            counts[first_harvest_match]+=pick==h.first;
            counts[first_next_match]+=pick==h.next;
            h.returned=true;
        }
        return pick;
    }
    void end(int slot, int feedback, unsigned before, unsigned after) {
        auto& h=lives[slot];
        if(feedback) {
            ++counts[signed_meals];
            if(!h.seen) {
                ++counts[ever_signed];
                counts[spoiled_first]+=feedback<0;
                h.first=before;
                h.next=after;
                h.seen=true;
            }
        }
    }
};
static FixedStudy gate;
extern "C" void gate_init(unsigned mode) {
    gate=FixedStudy{};
    gate.mode=mode;
    for(int j=0;j<kInitialPopulation;++j) gate.lives[j].uid=j+1;
}
extern "C" unsigned gate_count(std::uint64_t* out) {
    if(out) for(unsigned i=0;i<n_measures;++i) out[i]=gate.counts[i];
    return n_measures;
}
extern "C" int gate_selftest() {
    for(unsigned mode=0;mode<6;++mode) for(int outcome:{-1,1}) {
        gate_init(mode);
        if(gate.begin(0,1,13,0)!=0) return 1;
        gate.end(0,0,0,3);
        if(gate.begin(0,1,13,3)!=3) return 2;
        gate.end(0,outcome,3,7);
        const unsigned choices[]={7,0,3,7,independent_row(13,1),independent_row(13,0)};
        if(gate.begin(0,1,13,7)!=choices[mode]) return 3;
        gate.end(0,-outcome,7,5);
        if(gate.begin(0,1,13,5)!=(mode ? choices[mode] : 5)) return 4;
        gate.newborn(0,257);
        if(gate.begin(0,257,13,0)!=0 || gate.lives[0].blind!=independent_row(13,257)) return 5;
        if(gate.counts[before_receipt]!=3 || gate.counts[returned]!=1 ||
           gate.counts[ever_signed]!=1 || gate.counts[invalid]) return 6;
    }
    return 0;
}
