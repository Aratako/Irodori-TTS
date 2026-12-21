"""Optional CuTe DSL kernels. Import only after checking device support."""


def element_type(dtype):
    import cutlass
    import torch

    return {torch.float16: cutlass.Float16, torch.bfloat16: cutlass.BFloat16}[dtype]
