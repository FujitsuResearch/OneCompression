import os
import torch
from torch import distributed as dist


def _is_distributed():
    return (
        os.environ.get("RANK")       is not None and \
        os.environ.get("WORLD_SIZE") is not None and \
        os.environ.get("LOCAL_RANK") is not None
    )


def init_process_group():
    if not dist.is_initialized():
        if not _is_distributed():
            raise RuntimeError(
                "Please rerun the program with `torchrun --standalone --nproc_per_node=<N_GPUS>` path/to/script.py."
            )
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK")))
        dist.init_process_group(
            world_size=int(os.environ.get("WORLD_SIZE")),
            rank=int(os.environ.get("RANK")),
        )


def destroy_process_group():
    if dist.is_initialized():
        dist.destroy_process_group()
    
    
def shard_model_input(
    model_inputs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    
    inps = model_inputs['input_ids']
    
    n_samples = inps.size(0)
    world_size = dist.get_world_size()
    local_shard_size = n_samples // world_size
    
    if n_samples % world_size != 0:
        raise ValueError("Number of calibrations must be divisible by world size.")
    
    start = dist.get_rank() * local_shard_size
    end = start + local_shard_size
    
    model_inputs["input_ids"] = inps[start:end]
    return model_inputs

__all__ = [
    "init_process_group",
    "destroy_process_group",
    "shard_model_input",
]
