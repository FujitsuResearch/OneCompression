"""Recorder of the Linear weights that transformer blocks hold in their forward passes.

Copyright 2025-2026 Fujitsu Ltd.
"""

import torch


def record_linear_weights_in_block_forwards(
    model: torch.nn.Module, blocks: torch.nn.ModuleList
) -> dict[str, torch.Tensor]:
    """Record the Linear weights of each block every time the block runs.

    Architecture-aware QEP releases a processed block to the meta device, so the weights that
    it applied cannot be read from ``model`` after the run. The block's last forward pass
    runs with all of them applied.

    Args:
        model (torch.nn.Module): Model that contains ``blocks``.
        blocks (torch.nn.ModuleList): Transformer blocks to record.

    Returns:
        dict[str, torch.Tensor]: Copies of the weights in the latest forward pass of their
        block, keyed by module name in ``model``. Filled in while the blocks run.
    """
    names = {module: name for name, module in model.named_modules()}
    blocks_of_model = set(blocks)
    weights: dict[str, torch.Tensor] = {}

    def record_weights(block: torch.nn.Module, _args: object, _output: object) -> None:
        # The full-precision reference is a deepcopy of the block and carries this hook too.
        if block not in blocks_of_model:
            return
        for module in block.modules():
            if isinstance(module, torch.nn.Linear):
                weights[names[module]] = module.weight.detach().clone()

    for block in blocks:
        block.register_forward_hook(record_weights)
    return weights
