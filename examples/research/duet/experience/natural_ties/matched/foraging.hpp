// Passive calculations on genuine, unmodified control choices.
namespace {
struct Forage {
    struct Cell {
        long probes{},different{},actions{},food{},rest{},to_food{},to_rest{};
        long good{},bad{},zero{},actual{},opposite{};
        void emit() const {
            for (auto v:{probes,different,actions,food,rest,to_food,to_rest,good,bad,zero,actual,opposite})
                out<<','<<v;
        }
    };
    inline static std::ofstream out;
    Cell cells[4]{};
    long sampled{};

    void observe(const Habitat& env,std::uint64_t tick,const Arena& z,int j,
                 const std::uint8_t* row,uint2 key,const Decision& d) {
        if (tick%5!=2) return;
        ++sampled;
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        if (!Natural::ready(1,net,h)) return;
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        const int a=(h.age-1)%2,b=(h.age-2)%2;
        const bool same=h.sites[a]==site && h.sites[b]==site;
        const bool tied=h.back(1)==h.back(2);
        int group=tied ? 2 : 3;
        if (tied && same && !h.amounts[a] && !h.fees[a]) {
            if (h.amounts[b]>0 && h.back(2)>h.back(3)) group=0;
            if (h.amounts[b]<0 && h.back(2)<h.back(3)) group=1;
        }
        auto& m=cells[group];
        ++m.probes;
        m.food+=d.real==5;
        m.rest+=d.real==0;
        int other_scores[kActions];
        m.different+=Natural::evaluate(1,net,h,z.env.gain,other_scores);
        const int other=controller_action(row,j,memory::mask & ~kMutation,key,0,other_scores);
        m.actions+=d.real!=other;
        m.to_food+=d.real==0 && other==5;
        if (d.real==5 && other==0) {
            ++m.to_rest;
            m.good+=d.harvest>0;
            m.bad+=d.harvest<0;
            m.zero+=!d.harvest;
            m.actual+=d.harvest;
            m.opposite+=(env.spoiled(site,tick-1,384) ? -1 : 1)*abs(d.harvest);
        }
    }
    void emit(unsigned seed,unsigned field,int part) {
        out<<seed<<','<<field<<','<<part<<','<<sampled;
        for (const auto& m:cells) m.emit();
        out<<'\n';
        *this=Forage{};
    }
};
}
