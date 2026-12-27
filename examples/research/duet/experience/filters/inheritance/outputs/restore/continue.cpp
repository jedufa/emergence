// Follow the observed fourth-replaced branch, before the four new continuations.
    source.subset=1;
    for (int j=1;j<=4;++j)
        window(seed,"pool128",*z,source,env,"fourth",j,nullptr);
    save(*z,"fourth");
    assert(z->live());
    for (int mode=0;mode<4;++mode) {
        auto copy=std::make_unique<Arena>(*z);
        auto w=std::make_unique<LongWatch>(source);
        w->subset=mode;
        for (int j=5;j<=8;++j)
            window(seed,"pool128",*copy,*w,env,mode ? "fourth":"restore",j,nullptr);
        save(*copy,std::to_string(mode));
    }
    return std::cout.flush() ? 0 : 1;
}
