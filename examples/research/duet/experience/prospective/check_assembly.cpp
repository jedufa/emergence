#define ASSEMBLY_TEST
#include "assembly.cpp"

int main() {
    // The test uses three initial slots as a synthetic family, with
    // deliberately complementary memory alleles. No real births occur.
    auto z=create(1050000013u,forager,true,true,rule);
    z->reset();
    Assembly check;
    const auto key=rng_tick_key(z->w.header(),0);
    const int j=2;
    LifecycleEventRow e{};
    e.agent_id=z->w.ids()[j];
    e.parent_a_id=z->w.ids()[0];
    e.parent_b_id=z->w.ids()[1];
    const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
    const int a=bits&1u,b=(bits>>1)&1u;
    auto& p=z->genes[0];
    auto& q=z->genes[1];
    auto& g=z->genes[j];
    for (auto* pair:{&p,&q,&g}) pair->reset(2);
    auto classify=[&]() {
        for (int i=0;i<3;++i) z->net[i].express(z->genes[i],false);
        return check.inspect_child(*z,j,e,key);
    };
    assert(classify()==nonpositive);
    p.copy[a].bases[input(0)]=1;
    q.copy[b].bases[input(1)]=1;
    q.copy[b].bases[link(1,0)]=-1;
    q.copy[b].bases[motor(1,5)]=1;
    g.copy[0]=p.copy[a];
    g.copy[1]=q.copy[b];
    assert(classify()==assembled_unique);
    assert(check.example.draw[2*a+b]>0);
    // Compare the four combinations and the two parents in the child's
    // own current context. Only one combination exhibits the switch.
    z->w.header()[kNextAbsoluteTick]=3;
    field<std::int16_t>(z->w.row,kEnergyOffset)[j]=56;
    z->record[j].push(51,z->w.positions()[j],0);
    z->record[j].push(56,z->w.positions()[j],6);
    z->net[j].step(51,limit);
    z->net[j].step(56,limit);
    check.substitutions(*z,j,z->w.row,key);
    assert(check.both==1 && check.no_parents==1 && check.no_other_draw==1);
    assert(check.witness.tick==4 && check.witness.gain[2*a+b]==5);
    field<std::int16_t>(z->w.row,kEnergyOffset)[j]=30;
    z->w.header()[kNextAbsoluteTick]=0;

    g.copy[0].bases[rank(0)]=1;
    assert(classify()==assembled_edited);
    g.copy[0]=p.copy[a];
    p.copy[1-a]=p.copy[a];
    assert(classify()==assembled_exact);
    p.copy[1-a]=q.copy[b];
    assert(classify()==parental);
    q.copy[b].bases[link(1,0)]=0;
    assert(classify()==point);
    p.copy[a]=g.copy[1];
    p.copy[a].bases[input(0)]=1;
    q.copy[b].reset(2);
    q.copy[b].bases[motor(1,5)]=-1;
    g.copy[0]=p.copy[a];
    g.copy[1]=q.copy[b];
    assert(classify()==nonpositive);
    g.copy[1].edit(1);
    assert(classify()==resize_only_suffices);
}
