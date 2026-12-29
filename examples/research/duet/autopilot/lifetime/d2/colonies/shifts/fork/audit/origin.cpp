#include "model.hpp"

// Prefix search from founding seeds. A two-bit history is set by actual gathers
// in the current and preceding signed blocks, then shifted at every blank.
struct Life {
    Item x;
    int serial,key;
    int evidence=0,previous_rule=-1;
};

Number initial(Engine& paired,Engine& extra,int arm) {
    Number base=legal_masks[pick(paired,6)];
    base+=8*legal_masks[pick(paired,6)];
    Number bits=pick(paired,4096);
    if (arm==2) {
        base+=64*legal_masks[pick(extra,6)];
        base+=512*legal_masks[pick(extra,6)];
        return base+((extra()%(Number(1)<<48))<<12);
    }
    Number layout=base;
    for (int j=0;j<12;j++) layout|=((bits>>j)%2)<<(12+2*j);
    return layout+(base<<6)+((layout-base)<<24);
}

void history(int id,int arm) {
    Engine paired(98255150000ULL+id),extra(31579900000ULL+id);
    Engine offers(41891380000ULL+id),seats(55172900000ULL+id);
    Engine mutations(59571130000ULL+id),birth(81385000000ULL+id),rule(74199000000ULL+id);
    std::array<Life,size_world> residents;
    int serial=0;
    for (auto& life:residents) {
        Number g=initial(paired,extra,arm);
        life={{g,sign_draw(birth),pick(birth,2)},++serial,label_map(g)};
        assert(life.key<0);
    }
    int winner=-1,who=-1,after=-1,alternate=-1;
    std::vector<int> vacancies;
    std::vector<Life> kids;
    for (int t=0;t<65536;t++) {
        vacancies.clear();
        kids.clear();
        for (int i=0;i<size_world;i++) {
            Life& life=residents[i];
            Item& x=life.x;
            if (x.energy<=0) {
                vacancies.push_back(i);
                continue;
            }
            int cue=0;
            if (x.blank) {
                bool change=pick(rule,16)==0;
                bool eligible=change && life.key>=0 && life.evidence==3 &&
                    label(life.key,x.state)==2*x.rule+(x.food==1);
                life.previous_rule=eligible?x.rule:-1;
                life.evidence=2*(life.evidence%2);
                x.blank=0;
                x.rule^=change;
                if (x.rule) x.food=-x.food;
            } else {
                cue=sign_draw(offers);
                x.blank=pick(offers,5)==0;
            }
            int net=apply(x,cue);
            if (x.energy<=0) {
                vacancies.push_back(i);
                continue;
            }
            if (net!=-1 && cue) life.evidence|=1;
            if (winner<0 && cue && net==-10 && life.previous_rule>=0) {
                winner=i;
                who=life.serial;
                after=x.state;
                int new_pref=x.food==1;
                assert(label(life.key,after)==new_pref+2*x.rule);
                for (int k=0;k<4;k++) {
                    if (label(life.key,k)==new_pref+2*life.previous_rule) alternate=k;
                }
                assert(alternate>=0 && alternate!=after);
            }
            if (x.energy>=128) {
                x.energy-=64;
                auto g=inherit(x.g,mutation(mutations));
                auto key=g==x.g?life.key:label_map(g);
                kids.push_back({{g,sign_draw(birth),pick(birth,2)},++serial,key});
            }
        }
        for (const Life& child:kids) {
            int target;
            if (!vacancies.empty()) {
                int k=pick(seats,vacancies.size());
                target=vacancies[k];
                std::swap(vacancies[k],vacancies.back());
                vacancies.pop_back();
            } else target=pick(seats,size_world);
            residents[target]=child;
        }
        if (winner>=0) {
            if (residents[winner].serial!=who) winner=-1;
            std::cout<<id<<' '<<arm<<' '<<t<<' '<<who<<' '<<winner<<' '<<after<<' '<<alternate;
            if (winner>=0) for (const auto& life:residents) {
                const auto& x=life.x;
                std::cout<<' '<<x.g<<' '<<x.food<<' '<<x.rule<<' '<<x.state<<' '<<x.energy<<' '<<x.blank;
            }
            std::cout<<'\n';
            return;
        }
        if (vacancies.size()==size_world) break;
    }
    std::cout<<id<<' '<<arm<<" none\n";
}

int main() {
    int id,arm;
    while (std::cin>>id>>arm) history(id,arm);
    assert(std::cin.eof());
}
