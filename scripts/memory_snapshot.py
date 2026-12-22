"""Collect memory usage from the current tensor-parallel rank."""

import os


def snapshot(model, reset=False):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    torch.npu.synchronize()
    free, total = torch.npu.mem_get_info()
    data = dict(rank=get_tensor_model_parallel_rank(), pid=os.getpid(),
                device=str(next(model.parameters()).device),
                allocated_bytes=torch.npu.memory_allocated(),
                reserved_bytes=torch.npu.memory_reserved(),
                peak_allocated_bytes=torch.npu.max_memory_allocated(),
                peak_reserved_bytes=torch.npu.max_memory_reserved(),
                device_free_bytes=free, device_total_bytes=total)
    if reset:
        torch.npu.reset_peak_memory_stats()
    data['peak_reset_after_snapshot'] = reset
    return data
