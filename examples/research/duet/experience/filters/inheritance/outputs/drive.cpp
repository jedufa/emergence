// Append in the temporary instrumented opening driver.
int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=2 || !(std::cin>>seed)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int i=1;i<=24;++i) window(seed,"pool128",*z,source,env,"source",i,nullptr);
    auto save=[&](Arena& world,const std::string& phase) {
        if (!world.live()) return;
        auto* frame=std::fopen((std::string(argv[1])+"."+phase).c_str(),"wbx");
        assert(frame);
        boundary(world,frame,frame);
        if (std::fclose(frame)) std::abort();
    };
    save(*z,"source");
    source.pool=false;
    unsigned key;
    int count=0;
    while (std::cin>>key) {
        ++count;
        const Habitat field(key,interleaved,2,limit,60);
        for (int mode=0;mode<4;++mode) {
            auto copy=std::make_unique<Arena>(*z);
            auto w=std::make_unique<LongWatch>(source);
            w->subset=mode;
            for (int j=1;j<=4;++j)
                window(seed,"pool128",*copy,*w,field,mode ? "third":"frozen",j,nullptr);
            save(*copy,std::to_string(key)+"."+std::to_string(mode));
        }
    }
    return count==5 && std::cout.flush() ? 0 : 1;
}
