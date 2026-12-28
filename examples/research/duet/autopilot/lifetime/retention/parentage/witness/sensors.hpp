// Read-only observation inside the temporary native choice function,
// after sensor encoding and before the packed dot product.
if (collect_scores && ids[slot]==176011 && age[slot]<305) {
    assert(kFeatures==16 && kActions==7 && action_adjustments && !gather_offset);
    if (!age[slot]) {
        const auto* alleles=field<std::int8_t>(row,kPolicyAllelesOffset);
        for (int h=0;h<2;++h) {
            sensor_176011_log<<"A "<<h;
            for (int i=0;i<kFeatures*kActions;++i)
                sensor_176011_log<<' '<<int(alleles[policy_allele_index(h,i,slot)]);
            sensor_176011_log<<'\n';
        }
        sensor_176011_log<<"W";
        for (int i=0;i<kFeatures;++i) for (int a=0;a<kActions;++a) {
            const auto group=std::uint32_t(policy[expressed_policy_index(a,i/4,slot)]);
            sensor_176011_log<<' '<<int(std::int8_t((group>>(8*(i%4)))&255u));
        }
        sensor_176011_log<<'\n';
    }
    sensor_176011_log<<"S "<<header[kNextAbsoluteTick]+1<<' '<<age[slot]<<' '<<site<<' '
        <<gate::before[slot]<<' '<<int(gate::fee[slot])<<' '<<energy[slot]<<' '<<health[slot]
        <<' '<<resource[site]<<' '<<int(wdl[site])<<' '<<int(jungle[site])<<' '<<impact[site]
        <<' '<<pending[site]<<' '<<scent[site]<<' '<<waste[site]<<' '<<(occupancy[north]==kEmpty)
        <<' '<<(occupancy[east]==kEmpty)<<' '<<int(terrain[site]);
    for (auto v:features) sensor_176011_log<<' '<<int(v);
    for (int i=0;i<kActions;++i) sensor_176011_log<<' '<<action_adjustments[i];
    sensor_176011_log<<'\n';
}
