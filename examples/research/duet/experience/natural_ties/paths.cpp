// Appended to the temporary copy of opening/long.cpp.
int main(int argc,char** argv) {
    unsigned seed;
    std::string phase;
    if (argc!=2 || !(std::cin>>seed>>phase) || (phase!="measure" && phase!="test")) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    auto source=std::make_unique<LongWatch>(argv[1],nullptr);
    auto save=[&](Arena& world,const std::string& name) {
        if (!world.live()) return;
        auto* frame=std::fopen((std::string(argv[1])+"."+name).c_str(),"wbx");
        assert(frame);
        boundary(world,frame,frame);
        if (std::fclose(frame)) std::abort();
    };
    source->pool=true;
    for (int j=1;j<=24;++j) window(seed,"pool128",*z,*source,env,"source",j,nullptr);
    save(*z,"source");
    source->pool=false;
    for (int j=1;j<=4;++j) window(seed,"pool128",*z,*source,env,"hard",j,nullptr);
    save(*z,"entry");
    assert(z->live());
    const bool study=phase=="test";
    unsigned key;
    int count=0;
    while (std::cin>>key) {
        ++count;
        const Habitat field(key,interleaved,2,limit,60);
        for (int mode=study ? 0 : -2;mode<=(study ? 6 : -2);++mode) {
            auto copy=std::make_unique<Arena>(*z);
            auto w=std::make_unique<LongWatch>(*source);
            w->mode=mode;
            for (int j=5;j<=(study ? 8 : 5);++j)
                window(seed,"pool128",*copy,*w,field,"frozen",j,nullptr);
            save(*copy,std::to_string(key)+"."+std::to_string(mode));
        }
    }
    return count==(study ? 3 : 1) && std::cout.flush() ? 0 : 1;
}
