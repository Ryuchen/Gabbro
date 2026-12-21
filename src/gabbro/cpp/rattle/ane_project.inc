// Rattle-Metal ane_project.rt SHA-256 722612b2e21795af81e9a64fc34dae9a84056f73a5c251e117c92f8ba7889d07
{
    const unsigned rt_args[] = {unsigned(n), unsigned(tile), unsigned(short_tile), unsigned(prompt)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned rt1, unsigned rt2, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return events_ready();
        case 1: project_tiles(rt0); return 0;
        case 2: prepare_rows(); return 0;
        case 3: project_rows(rt0, rt1, rt2); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_ane_project, rt_args, rt_call);
}
