#pragma once
namespace {
// A compact on-chip working set. Slots span multiple occupants within
// one launch. All immutable fields are refreshed after each birth.
// Also offer the same operations on the original row for comparison.
struct Frame {
#ifdef FINAL_FRAME
    std::uint16_t pos[kCapacity];
    std::int16_t energy[kCapacity];
    unsigned identity[kCapacity],life[kCapacity];
    // identity = 25-bit UID and seven low lifespan trait bits.
    // life = 10-bit age, signed 8-bit health, sex, movement, uptake,
    // WDL resistance and jungle resistance (27 bits altogether).
    __device__ void load(std::uint8_t* row,int j) {
        const auto* tr=field<std::int16_t>(row,kExpressedTraitOffset);
        pos[j]=field<std::uint16_t>(row,kPositionOffset)[j];
        energy[j]=field<std::int16_t>(row,kEnergyOffset)[j];
        identity[j]=unsigned(field<std::uint64_t>(row,kAgentIdOffset)[j]) |
                     ((unsigned(abs(int(tr[expressed_trait_index(6,j)])))&127u)<<25);
        life[j]=(unsigned(tr[expressed_trait_index(0,j)]<0)<<18) |
                ((abs(int(tr[expressed_trait_index(1,j)]))&1u)<<19) |
                ((abs(int(tr[expressed_trait_index(2,j)]))&3u)<<20) |
                ((abs(int(tr[expressed_trait_index(3,j)]))&3u)<<22) |
                ((abs(int(tr[expressed_trait_index(4,j)]))&7u)<<24);
        update(j, field<std::uint16_t>(row,kAgeOffset)[j],field<std::int16_t>(row,kHealthOffset)[j]);
    }
    __device__ int age(int j) const { return life[j]&1023; }
    __device__ int health(int j) const { return int(life[j]<<14)>>24; }
    __device__ unsigned uid(int j) const { return identity[j]&0x1ffffffu; }
    __device__ int span(int j) const { return 384+(identity[j]>>25); }
    __device__ unsigned sex(int j) const { return (life[j]>>18)&1; }
    __device__ int move(int j) const { return (life[j]>>19)&1; }
    __device__ int gain(int j) const { return 4+((life[j]>>20)&3); }
    __device__ int resist(int j) const { return (life[j]>>22)&3; }
    __device__ int tolerance(int j) const { return (life[j]>>24)&7; }
    __device__ void update(int j,int age,int health) {
        life[j]=(life[j]&~0x3ffffu)|unsigned(age)|((unsigned(health)&255u)<<10);
    }
    __device__ void flush(std::uint8_t* row,int j) const {
        field<std::uint16_t>(row,kPositionOffset)[j]=pos[j];
        field<std::int16_t>(row,kEnergyOffset)[j]=energy[j];
        field<std::uint16_t>(row,kAgeOffset)[j]=age(j);
        field<std::int16_t>(row,kHealthOffset)[j]=health(j);
    }
#else
    std::uint8_t* row;
    std::uint16_t* pos;
    std::int16_t* energy;
    const std::int16_t* tr;
    __device__ explicit Frame(std::uint8_t* bytes)
        :row(bytes),pos(field<std::uint16_t>(row,kPositionOffset)),
         energy(field<std::int16_t>(row,kEnergyOffset)),tr(field<std::int16_t>(row,kExpressedTraitOffset)) {}
    __device__ void load(std::uint8_t*,int) {}
    __device__ void flush(std::uint8_t*,int) const {}
    __device__ int age(int j) const { return field<std::uint16_t>(row,kAgeOffset)[j]; }
    __device__ int health(int j) const { return field<std::int16_t>(row,kHealthOffset)[j]; }
    __device__ unsigned uid(int j) const { return unsigned(field<std::uint64_t>(row,kAgentIdOffset)[j]); }
    __device__ int trait(int n,int j) const { return abs(int(tr[expressed_trait_index(n,j)])); }
    __device__ int span(int j) const { return 384+(trait(6,j)&127); }
    __device__ unsigned sex(int j) const { return tr[expressed_trait_index(0,j)]<0; }
    __device__ int move(int j) const { return trait(1,j)&1; }
    __device__ int gain(int j) const { return 4+(trait(2,j)&3); }
    __device__ int resist(int j) const { return trait(3,j)&3; }
    __device__ int tolerance(int j) const { return trait(4,j)&7; }
    __device__ void update(int j,int age,int health) {
        field<std::uint16_t>(row,kAgeOffset)[j]=age;
        field<std::int16_t>(row,kHealthOffset)[j]=health;
    }
#endif
};
#ifdef FINAL_FRAME
static_assert(sizeof(Frame)==6144);
#endif
}
