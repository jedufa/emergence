// The only input to an actor's world remains its original history.
// Score each new controller on a detached copy, with no simulation.
struct Stimulus { int action,reading,ordinary[kActions]; };
std::array<Stimulus,305> tape{};
std::array<std::string,kCapacity*2> current;
std::ofstream forms;

void start_scan(const std::string& base) {
    std::ifstream in(base+".stimuli");
    for (auto& step:tape) {
        in>>step.action>>step.reading;
        for (auto& x:step.ordinary) in>>x;
        assert(in);
    }
    assert(tape[8].reading==84 && tape[7].reading==78 && tape.back().action==0);
    forms.open(base+".forms");
    assert(forms);
}

int test_pair(growth::Circuit copy,int gain) const {
    // Zero denotes a joint response. A positive code gives the first
    // wrong ordinary choice. A negative code is an altered disagreement
    // on a required prefix or a failed terminal contrast.
    assert(gain==96);
    for (int changed:{0,1}) {
        std::fill(copy.h.begin(),copy.h.end(),0);
        for (int k=0;k<305;++k) {
            const auto& item=tape[k];
            int points[7];
            copy.scores(copy.h.data(),gain,points);
            for (int a=0;a<7;++a) points[a]+=item.ordinary[a];
            const int action=int(std::max_element(points,points+7)-points);
            const int target=k==304 && changed ? 5 : item.action;
            if (action!=target || (k==304 && std::count(points,points+7,points[action])!=1))
                return (k+1)*(changed ? -1 : 1);
            if (k!=304) copy.step(changed && k==8 ? 78 : item.reading,limit);
        }
    }
    return 0;
}

void emit_form(Arena& z,int j,int a,int b,unsigned bits,int twin) {
    const auto& g=z.genes[j];
    forms<<member[j].uid<<' '<<z.w.header()[kNextAbsoluteTick];
    for (int i=0;i<2;++i) {
        int p=i ? b : a;
        const int chosen=(bits>>i)&1u;
        if (p>=0) assert(current[2*p+chosen]==sequence(z.genes[p].copy[chosen]));
        auto token=p<0 ? 0 : 2*member[p].uid+chosen;
        current[2*j+i]=sequence(g.copy[i]);
        forms<<' '<<token<<' '<<current[2*j+i];
    }
    forms<<' '<<twin<<' '<<test_pair(z.net[j],z.env.gain)<<'\n';
}
