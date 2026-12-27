    // Append after the common history in the temporary CPU driver.
    unsigned previous;
    if (!(std::cin>>previous)) return 3;
    auto record=[&](Trajectory& a,unsigned field,int mode) {
        save(*a.world,std::to_string(field)+"."+std::to_string(mode));
    };
    if (previous) {
        const Habitat old(previous,interleaved,2,limit,60);
        for (int mode:{0,5,6}) {
            Trajectory a(*z,*source);
            uncoupled(a,seed,old,mode);
            record(a,previous,mode);
        }
    }
    unsigned key;
    int count=0;
    while (std::cin>>key) {
        ++count;
        const Habitat field(key,interleaved,2,limit,60);
        {
            Trajectory a(*z,*source);
            uncoupled(a,seed,field,0);
            record(a,key,0);
        }
        for (bool typed:{false,true}) {
            Trajectory a(*z,*source),b(*z,*source);
            matched(a,b,seed,field,typed);
            record(a,key,typed ? 3 : 1);
            record(b,key,typed ? 4 : 2);
        }
    }
    return count==3 && std::cout.flush() ? 0 : 1;
}
