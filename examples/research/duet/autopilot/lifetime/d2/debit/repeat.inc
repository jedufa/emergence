    // At this point all six original arms have finished on separate copies.
    // Re-read exactly the original two sets of signs from the fixed input.
    pricing::check_debit();
    std::cout<<"charges\n";
    for (int gap:{4,12}) {
        int duration, cue[48], other[48];
        if (!(std::cin>>duration) || duration!=gap) std::abort();
        for (int i=0;i<48;++i) {
            if (!(std::cin>>cue[i]>>other[i])) std::abort();
            assert(abs(cue[i])==1 && abs(other[i])==1);
        }
        for (int period:{1,4,8,16}) for (int off=0;off<period;++off) {
            pricing::period=period;
            pricing::offset=off;
            std::cout<<"price "<<gap<<' '<<period<<' '<<off<<'\n';
            for (int initial:{-1,1}) for (auto code:{interrupt::full,interrupt::one_step})
                interrupt::run(z,parent,j,tables[int(code)],initial,code,cue,other,gap);
        }
    }
