// Rattle-Metal delivery.rt SHA-256 63d5bebffd17b44ccc7067da2119541b3a2f5bbace959c1935449347ba97ee61
{
    const unsigned rt_args[] = {unsigned(id), unsigned(generated), unsigned(limit)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return emit(rt0);
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    return rattle::run(rattle::rattle_delivery, rt_args, rt_call);
}
