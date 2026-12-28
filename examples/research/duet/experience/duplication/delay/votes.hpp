// Final votes only. All upstream states for a real or replaced vote come
// from that vote's own full computation. Clipping is retained in both.
unsigned difference(const Circuit& net) {
    assert(!extra::law);
    Circuit pulse=net;
    for (auto& pair:pulse.queue) pair[0]=pair[1]=0;
    std::fill(pulse.h.begin(),pulse.h.end(),0);
    int third[6]{},fourth[6]{};
    unsigned other=0,matched=0;
    for (int k=1;k<=18;++k) {
        pulse.advance(k==1,limit,0);
        for (int i=0;i<net.size();++i) {
            if (k==3) third[i]=pulse.h[i];
            else if (k==4) fourth[i]=pulse.h[i];
            else if (pulse.h[i]) other|=1u<<i;
        }
    }
    for (int i=0;i<net.size();++i)
        if (third[i] && third[i]==-fourth[i]) matched|=1u<<i;
    return matched & ~other;
}

int holders(const Arena& z) {
    int count=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& net=z.net[j];
        unsigned d=difference(net);
        bool has=false;
        for (int i=0;i<net.size();++i) if ((d>>i)&1u)
            for (int k=1;k<kActions;++k) has|=net.units[i].out[k]!=net.units[i].out[0];
        count+=has;
    }
    return count;
}
