// Canonical W32 state on entry and exit. During a launch, the two word
// planes below are authoritative for Duet's environment.
#pragma once
namespace {
struct Cell {
    unsigned food, climate;
    __device__ int resource() const { return food>>24; }
    __device__ int scent() const { return (food>>12)&4095u; }
    __device__ int waste() const { return food&4095u; }
    __device__ int damage() const { return climate&4095u; }
    __device__ int terrain() const { return (climate>>12)&3u; }
    __device__ int jungle() const { return (climate>>14)&63u; }
    __device__ int active() const { return (climate>>20)&7u; }
    __device__ int pending() const { return (climate>>23)&7u; }
    // Zero = unscheduled. Otherwise 1 + due - tick, before this tick.
    __device__ int timer() const { return (climate>>26)&7u; }

    __device__ static unsigned pack(int res,int odor,int trash) {
        return (unsigned(res)<<24)|(unsigned(odor)<<12)|unsigned(trash);
    }
    __device__ static unsigned encode(int loss,int land,int trees,int hazard,int debt,int alarm) {
        return loss|(land<<12)|(trees<<14)|(hazard<<20)|(debt<<23)|(alarm<<26);
    }
    __device__ static Cell read(const std::uint8_t* row,int i,unsigned first) {
        const auto due=field<std::uint64_t>(row,kWdlDueOffset)[i];
        return {pack(field<std::uint16_t>(row,kResourceOffset)[i],
                     field<std::uint16_t>(row,kScentOffset)[i],
                     field<std::uint16_t>(row,kWasteOffset)[i]),
                encode(field<std::uint16_t>(row,kEedImpactOffset)[i],
                       field<std::uint8_t>(row,kTerrainOffset)[i],
                       field<std::uint8_t>(row,kJungleOffset)[i],
                       field<std::uint8_t>(row,kWdlActiveOffset)[i],
                       field<std::uint16_t>(row,kEedPendingOffset)[i],
                       due ? 1u+unsigned(due)-first : 0u)};
    }
    __device__ void write(std::uint8_t* row,int i,unsigned next) const {
        field<std::uint16_t>(row,kResourceOffset)[i]=resource();
        field<std::uint16_t>(row,kScentOffset)[i]=scent();
        field<std::uint16_t>(row,kWasteOffset)[i]=waste();
        field<std::uint16_t>(row,kEedImpactOffset)[i]=damage();
        field<std::uint8_t>(row,kJungleOffset)[i]=jungle();
        field<std::uint8_t>(row,kWdlActiveOffset)[i]=active();
        field<std::uint16_t>(row,kEedPendingOffset)[i]=pending();
        field<std::uint64_t>(row,kWdlDueOffset)[i]=timer() ? next+timer()-1 : 0;
    }
    __device__ unsigned step(int diffused,unsigned bits) {
        // Duet-specific bounds: carrying <=159, initial resource <=79,
        // sole occupancy allows <=7 pending after each full site update.
        int loss=min(4095,damage()+pending());
        int before=max(0,resource()-(loss ? max(1,loss>>5) : 0));
        int trash=max(0,diffused-1);
        int limit=96+int(bits&63u)-8*terrain();
        int gain=1+int((bits>>6)&3u)+(terrain()==0);
        int after=min(limit,before+max(0,gain-(trash>>5)));
        int alarm=timer(), hazard=max(0,active()-1);
        unsigned delta=(unsigned(pending()!=0)<<kEedDeltaShift) |
                       (unsigned(after!=before)<<kPatchDeltaShift);
        if (alarm) {
            if (--alarm==0) {
                hazard=4;
                delta|=1u<<kWdlDeltaShift;
            }
        } else if (!hazard && (bits&256u)) {
            alarm=2;  // due = tick+2, encoded relative to tick+1
            delta|=1u<<kWdlDeltaShift;
        }
        const int draw=(bits>>9)&7;
        const int trees=clamp_int(jungle()+(draw==0)-(draw==1),0,63);
        delta|=unsigned(trees!=jungle())<<kJungleDeltaShift;
        food=pack(after,max(0,scent()-1),trash);
        climate=encode(max(0,loss-1),terrain(),trees,hazard,0,alarm);
        return delta;
    }
    __device__ void visit(int uptake) {
        food=pack(resource()-uptake,min(4095,scent()+2),min(4095,waste()+1+uptake));
        climate|=unsigned(uptake)<<23; // step cleared pending, one visitor
    }
};

struct Board {
    unsigned food[kSites],climate[kSites];
    __device__ Cell get(int i) const { return {food[i],climate[i]}; }
    __device__ void put(int i,Cell v) { food[i]=v.food; climate[i]=v.climate; }
    __device__ int diffuse(int i) const {
        const int center=food[i]&4095;
        int v=center;
        #pragma unroll
        for (int d=1;d<=4;++d) v+=(int(food[movement_target(i,d)]&4095)-center)/4;
        return v;
    }
};
static_assert(sizeof(Board)==8192);
} // namespace
