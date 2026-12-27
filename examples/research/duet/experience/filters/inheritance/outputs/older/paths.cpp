    source.subset=1;
    const Habitat previous(3820034805u,interleaved,2,limit,60);
    for (int j=1;j<=4;++j)
        window(seed,"pool128",*z,source,previous,"third",j,nullptr);
    save(*z,"entry");
    assert(z->live()==337);
    unsigned key;
    while (std::cin>>key) {
        const Habitat field(key,interleaved,2,limit,60);
        for (int mode=0;mode<5;++mode) {
            auto copy=std::make_unique<Arena>(*z);
            auto w=std::make_unique<LongWatch>(source);
            w->variant=mode;
            for (int j=5;j<=8;++j)
                window(seed,"pool128",*copy,*w,field,"third",j,nullptr);
            save(*copy,std::to_string(key)+"."+std::to_string(mode));
        }
    }
    return std::cout.flush() ? 0 : 1;
}
