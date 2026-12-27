// Injected in a disposable copy of assignment.cpp. No dependence on detector addresses.
        for (int j=0;j<kCapacity;++j) {
            auto& m=p.r[j];
            m.check=false;
            if (!z.w.alive(j)) continue;
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            if (net.size()<3 || h.age<3) continue;
            m.check=true;
            const int b=h.back(2);
            m.group=64*(1+sgn(h.back(1)-b));
            int current[kActions];
            net.scores(net.h.data(),z.env.gain,current);
            for (int k=0;k<2;++k) {
                int values[128],alt[kActions];
                const int replacement=k ? b+4 : std::max(1,b-4);
                h.replay(net,limit,values,128,3,replacement);
                net.scores(values,z.env.gain,alt);
                for (int a=0;a<kActions;++a)
                    m.delta[k][a]=alt[a]-current[a];
            }
        }
