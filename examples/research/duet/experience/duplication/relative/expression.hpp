// Included in the private CPU comparison after the original Duet helper code.
// The sequence and counters are independent of the experiment's diagnostics.
using Refs=std::array<std::array<std::uint8_t,6>,2>; // template index + 1, 0 ordinary

struct Wiring {
    int sense[6]{},incoming[6][6]{},motor_weight[6][kActions]{};
    int conflicts{},moved{},limited{},nested{},shared{};

    Wiring(const Pair& g,const Refs& refs,bool transfer) {
        const int n=g.size();
        assert(n<=6);
        for (int a:{0,1}) for (int i=0;i<6;++i)
            assert(refs[a][i]<=i && (!refs[a][i] || i<g.copy[a].size));
        int destinations[6]{};
        for (int i=0;i<n;++i) {
            int s=g.get(input(i));
            for (int j=0;j<i;++j) incoming[i][j]=g.get(link(i,j));
            for (int a:{0,1}) if (refs[a][i]) {
                int t=refs[a][i]-1;
                s+=sense[t];
                for (int j=0;j<t;++j) incoming[i][j]+=incoming[t][j];
            }
            sense[i]=sgn(s);
            for (int j=0;j<i;++j) incoming[i][j]=sgn(incoming[i][j]);
            for (int k=0;k<kActions;++k) motor_weight[i][k]=g.get(motor(i,k));
            const int a=refs[0][i], b=refs[1][i];
            if (a && b && a!=b) { ++conflicts; continue; }
            if (!a && !b) continue;
            const int t=std::max(a,b)-1;
            nested+=refs[0][t] || refs[1][t];
            shared+=destinations[t]++>0;
            if (!transfer) continue;
            for (int k=0;k<kActions;++k) {
                int& u=motor_weight[t][k];
                int& m=motor_weight[i][k];
                const int old=u+m,mass=std::abs(u)+std::abs(m);
                const int step=clamp_int(u/2,-6-m,6-m);
                limited+=step!=u/2;
                moved+=step!=0;
                u-=step;
                m+=step;
                assert(std::abs(m)<=6 && std::abs(u)<=6 && old==u+m &&
                       std::abs(u)+std::abs(m)<=mass);
            }
        }
    }

    void install(Circuit& net,int n) const {
        net.units.resize(n);
        net.edges.clear();
        net.h.assign(n,0);
        for (int i=0;i<n;++i) {
            auto& u=net.units[i];
            u.sense=sense[i];
            u.begin=int(net.edges.size());
            for (int j=0;j<i;++j) if (incoming[i][j]) net.edges.push_back({j,incoming[i][j]});
            u.end=int(net.edges.size());
            std::copy_n(motor_weight[i],kActions,u.out.begin());
        }
    }
};

// Check the stronger invariant for all histories by comparing the coefficients
// of the earlier rows and folding the indistinguishable new terminal into its
// template. No random stimulus is required.
void check_append(const Pair& g,const Refs& refs,bool transfer,const Wiring& resolved,int t) {
    const int row=g.size()-1;
    Refs before=refs;
    before[0][row]=before[1][row]=0;
    const Wiring other(g,before,transfer);
    assert(t>=0 && t<row && resolved.sense[row]==resolved.sense[t]);
    for (int j=0;j<row;++j) assert(resolved.incoming[row][j]==resolved.incoming[t][j]);
    for (int i=0;i<row;++i) {
        assert(resolved.sense[i]==other.sense[i]);
        for (int j=0;j<row;++j) assert(resolved.incoming[i][j]==other.incoming[i][j]);
        for (int k=0;k<kActions;++k) {
            assert(!other.motor_weight[row][k]);
            assert(other.motor_weight[i][k]==resolved.motor_weight[i][k]+
                   (i==t ? resolved.motor_weight[row][k] : 0));
        }
    }
}
