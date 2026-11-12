import os
import torch
import torch.nn as nn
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


@torch.no_grad()
def shard_expert_hessians(
    expert_modules_q: list[nn.Module]
) -> tuple[list[nn.Module], dict[nn.Module, int]]:
    """_summary_
    """
    if not dist.is_initialized():
        return expert_modules_q, None
    else:
        module_rank = {
            module: (i % dist.get_world_size()) for i, module in enumerate(expert_modules_q)
        }
        module_shard = [
            module for module in expert_modules_q if module_rank[module] == dist.get_rank()
        ]
        return module_shard, module_rank
    
from onecomp.quantizer._quantizer import Quantizer

@torch.no_grad()
def sync_quantized_expert(
    quantizer: Quantizer,
    module_rank: dict[nn.Module, int],
) -> None:
    if not dist.is_initialized():
        return
    else:
        for expert, src in module_rank.items():
            # Synchronize the quantization result
            name = quantizer.module_to_name[expert]
            result_obj = [quantizer.results.get(name) if dist.get_rank() == src else None]
            dist.broadcast_object_list(result_obj, src=src)
            if result_obj[0] is not None:
                quantizer.results[name] = result_obj[0]
            
            # Sync the dequantized expert weight
            dist.broadcast(expert.weight.data, src=src)

__all__ = [
    "init_process_group",
    "destroy_process_group",
    "shard_model_input",
    "shard_expert_hessians",
    "sync_quantized_expert",
]
