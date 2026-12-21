// Rattle-Metal tensor_transpose.rt SHA-256 4ffe32367c9bb41cdedbc219cb606d8fc1005748fa8dff8f30c9373fb3896ad3
{
    const unsigned rt_args[] = {unsigned(rank)};
    auto rt_call = [&](unsigned rt_op, unsigned rt0, unsigned, unsigned, unsigned, unsigned, unsigned) -> unsigned {
        switch (rt_op) {
        case 0: return axis_at(rt0);
        case 1: append_axis(rt0); return 0;
        default: throw std::logic_error("Unknown Rattle callback");
        }
    };
    rattle::run(rattle::rattle_tensor_transpose, rt_args, rt_call);
}
