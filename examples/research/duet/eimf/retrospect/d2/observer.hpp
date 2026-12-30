// Injected into a temporary copy of the exact archived simulator. Never writes
// to the world, consumes a draw or feeds a diagnostic back into reproduction.
struct Observer {
    struct Life {
        Word g;
        int parent, born, slot=-1, end=0, cause=0, first_read=0, first_difference=0;
        int shadow=0;
    };
    std::vector<Life> lives{{0,0,0}}; // serials start at one
    std::array<int,N> resident{};
    int pending=0;

    explicit Observer(const World& world) {
        for (int j=0;j<N;++j) {
            lives.push_back({world[j].g,0,0,j});
            resident[j]=j+1;
        }
    }

    void remove(int slot,int tick,int cause) {
        if (resident[slot]) {
            auto& x=lives[resident[slot]];
            x.end=tick;
            x.cause=cause;
            resident[slot]=0;
        }
    }

    void birth(int slot,int tick,Word g) {
        lives.push_back({g,resident[slot],tick});
    }

    void place(int slot,int tick) {
        remove(slot,tick,2); // includes displacement of an earlier placement this tick
        resident[slot]=pending++;
        lives[resident[slot]].slot=slot;
    }

    void observe(int slot,int tick,const Cell& cell,int bit,int gather,int net) {
        auto& self=lives[resident[slot]];
        if (!self.parent || self.first_difference) return;
        Word parent=lives[self.parent].g;
        if (parent==cell.g) return;
        // A parent copy starts cold and gets this individual's own offers.
        // Only follow the common exposure up to the first different action.
        int shadow_bit=3*self.shadow+bit%3;
        bool different=((parent>>shadow_bit)&1)!=Word(gather);
        bool survives=cell.energy+net>0;
        int offset=12+4*bit+2*(net>0);
        Word consulted=(Word(1)<<bit) | (survives ? Word(3)<<offset : 0);
        if (!self.first_read && ((parent^cell.g)&consulted)) self.first_read=tick;
        if (different) self.first_difference=tick;
        else if (survives) self.shadow=(parent>>(12+4*shadow_bit+2*(net>0)))&3;
    }

    void emit() const {
        for (std::size_t i=1;i<lives.size();++i) {
            const auto& x=lives[i];
            std::cout<<x.g<<' '<<x.parent<<' '<<x.born<<' '<<x.slot<<' '
                     <<x.end<<' '<<x.cause<<' '<<x.first_read<<' '<<x.first_difference<<'\n';
        }
    }
};
