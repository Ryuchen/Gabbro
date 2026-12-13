"""One process-local deployment of the compatible Qwen4 optimizations."""

from contextlib import contextmanager


def load_native():
    from gemm31 import preload
    from qsa28 import extension

    preload()
    return extension()


@contextmanager
def cumulative(fast):
    from cost31 import control
    from dynamic31 import vocab
    from fuse30 import install_fused
    from gdn29 import install_gdn
    from gemm31 import install_gemm
    from qsa28 import dispatch

    with (
        dispatch(fast, 72) as qsa,
        control("all") as decode,
        install_gdn("r8", "h16") as gdn,
        install_fused(True) as moe,
        install_gemm((31, 31)) as gemm,
        vocab("reuse") as head,
    ):
        yield dict(qsa=qsa, decode=decode, gdn=gdn, moe=moe, gemm=gemm, head=head)
