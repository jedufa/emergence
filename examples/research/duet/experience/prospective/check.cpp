#define PROSPECTIVE_TEST
#include "panel.cpp"

int main() {
    // At a fixed terminal energy, only a point change in the link
    // enables this prepared circuit to compare the last two readings.
    auto z=create(1050000013u,forager,true,true,rule);
    auto& g=z->genes[0];
    auto& c=z->net[0];
    g.reset(2);
    auto& a=g.copy[0].bases;
    a[input(0)]=a[input(1)]=1;
    a[motor(1,5)]=1;
    const Pair origin=g;
    const Strand* parents[]={&origin.copy[0],&origin.copy[1]};
    const auto key=rng_tick_key(z->w.header(),0);
    c.express(g,false);
    assert(select(*z,0,key,parents).strand==-1);
    a[link(1,0)]=-1;
    c.express(g,false);
    const Pair acted=g;
    const auto event=select(*z,0,key,parents);
    assert(event.strand==0 && event.site==link(1,0));
    assert(event.old==0 && event.now==-1 && event.with>0 && event.without==0);
    assert(event.with==battery(*z,0,key,c,true));
    assert(event.without==battery(*z,0,key,event.counter,true));
    assert(g.copy[0].bases==acted.copy[0].bases && g.copy[1].bases==acted.copy[1].bases);
    assert(c.h==Values(2,0));
    // A lone edit in a reserved rank cannot pass. It leaves the favorable
    // response in place. A second signed allele can also cancel the link.
    const Strand* previous[]={&acted.copy[0],&acted.copy[1]};
    a[rank(0)]=1;
    c.express(g,false);
    assert(select(*z,0,key,previous).strand==-1);
    a[rank(0)]=0;
    g.copy[1].bases[link(1,0)]=1;
    c.express(g,false);
    assert(select(*z,0,key,parents).strand==-1);
    assert(field<std::int16_t>(z->w.row,kEnergyOffset)[0]==30);
}
