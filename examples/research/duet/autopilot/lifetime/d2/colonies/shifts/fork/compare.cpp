// The shared mixed-colony simulator is compiled above this driver.
void cases(int id,int arm,int focal,int first,int alt,const World& pop) {
    if (focal>=0) {
        assert(pop[focal].state==first && pop[focal].energy>0 && exact(pop[focal].g));
        assert(first!=alt && first>=0 && first<4 && alt>=0 && alt<4);
    }
    for (int k=0;k<32;k++) {
        const Tape tape=make_tape(id,k);
        Word reserve=9822000000000ULL+64ULL*id+k;
        for (int q:{1,8,0,16}) {
            Score a=simulate(pop,focal,first,q,tape,reserve);
            Score b=simulate(pop,focal,alt,q,tape,reserve);
            int overlap=std::min(a.turns,b.turns);
            if (!std::equal(a.observations.begin(),a.observations.begin()+overlap,
                            b.observations.begin()))
                throw std::logic_error("unmatched exposure");
            assert(a.returned==b.returned);
            if (a.returned) {
                int gain=a.payment-b.payment;
                assert((gain==7 || gain==9 || gain==-7 || gain==-9) && (gain>0)==a.right);
                assert(a.right!=b.right);
                if (q==0 || q==16) assert(a.right==(q==0));
            } else {
                assert(a.turns==b.turns && a.family==b.family && a.births==b.births &&
                       a.death==b.death && a.displaced==b.displaced);
            }
            std::cout<<id<<' '<<arm<<' '<<k<<' '<<q;
            a.emit();
            b.emit();
            std::cout<<'\n';
        }
    }
}
} // namespace intervention

int main() {
    int id,arm,tick,actor,slot,first,alt;
    while (std::cin>>id) {
        if (!(std::cin>>arm>>tick>>actor>>slot>>first>>alt)) return 1;
        World pop{};
        if (slot>=0) for (Cell& x:pop) {
            if (!(std::cin>>x.g>>x.sign>>x.rule>>x.state>>x.energy>>x.gap)) return 2;
        }
        intervention::cases(id,arm,slot,first,alt,pop);
    }
    return std::cin.eof() && std::cout.flush()?0:3;
}
