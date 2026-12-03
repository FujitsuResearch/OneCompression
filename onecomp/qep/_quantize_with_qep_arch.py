"""
Architecture-aware Quantization with QEP Module

Copyright 2025-2026 Fujitsu Ltd.

Author: Yudai Fujimoto, Yuma Ichikawa

An architecture-aware implementation that exploits model structure to
reduce redundant forward passes and memory consumption.
For example, in Llama-like architectures, QKV layers share the same
input activations, so they can be captured once and reused.


"""

import copy
import math
from collections import OrderedDict
from logging import getLogger
from typing import Optional

import torch
from torch import nn

from onecomp.calibration import CalibrationConfig, prepare_calibration_dataset
from onecomp.model_config import ModelConfig
from onecomp.qep._qep_config import QEPConfig
from onecomp.quantizer._quantizer import Quantizer
from onecomp.quantizer.autobit import AutoBitQuantizer
from onecomp.quantizer.gptq._gptq import GPTQ, GPTQResult
from onecomp.quantizer.rtn.rtn_impl import run_rtn
from onecomp.utils.blockwise import (
    _PER_LAYER_INPUTS_KEY,
    block_holds_tensors_unmovable_to_meta,
    blocks_share_submodules_or_tensors,
    expand_kwargs_batch,
    forward_input,
    get_blocks_and_inputs,
    move_kwargs_to_device,
    prepare_block_kwargs,
)
from onecomp.utils.device import empty_cache
from onecomp.utils.quantization_progress import QuantizationProgressTracker

logger = getLogger(__name__)


def make_grouped_module(
    block: nn.Module,
    inps: torch.Tensor,
    kwargs: dict[str, torch.Tensor],
    device: torch.device,
) -> list[list[nn.Module]]:
    """Make groups of modules that share the same input activations.

    Args:
        block (nn.Module): The transformer block to analyze for grouping modules.
        inps (torch.Tensor): The input activations.
        kwargs (dict[str, torch.Tensor]): The keyword arguments for the forward pass.
        device (torch.device): The device to use for computation.

    Returns:
        list[list[nn.Module]]: A list of groups, where each group is a list of modules
        that share the same input activations.
    """
    # Store (module, raw_tensor) pairs.
    captured: list[tuple[nn.Module, torch.Tensor]] = []

    def hook(module, inp, _):
        tensor = inp[0] if isinstance(inp, tuple) else inp
        # Keep the tensor reference alive to prevent GC from reusing its id().
        captured.append((module, tensor))

    handlers = []
    for module in block.modules():
        if isinstance(module, nn.Linear):
            handlers.append(module.register_forward_hook(hook))

    with torch.no_grad():
        inp = inps[0].unsqueeze(0).to(device)
        pli = kwargs.get(_PER_LAYER_INPUTS_KEY)
        block_kwargs = expand_kwargs_batch(kwargs, 1)
        block_kwargs = prepare_block_kwargs(block_kwargs, block, pli, 0, 1, device)
        _ = block(inp, **block_kwargs)

    for handler in handlers:
        handler.remove()

    # Group by tensor identity: modules that received the exact same
    # Python object share one input activation.  This avoids the false
    # positives that value-based comparison (torch.equal)
    groups: list[list[nn.Module]] = []
    tid_to_idx: dict[int, int] = {}
    for module, tensor in captured:
        tid = id(tensor)
        if tid in tid_to_idx:
            groups[tid_to_idx[tid]].append(module)
        else:
            tid_to_idx[tid] = len(groups)
            groups.append([module])

    del captured

    # Split groups by in_features so that modules with different input
    # dimensions (e.g. MoE router vs expert down_proj) stay separate.
    result = []
    for group in groups:
        by_dim = OrderedDict()
        for module in group:
            dim = module.in_features
            if dim not in by_dim:
                by_dim[dim] = []
            by_dim[dim].append(module)
        result.extend(by_dim.values())

    return result


@torch.no_grad()
def compute_hessian_and_crossterm(
    block_q: nn.Module,
    block_f: nn.Module,
    module_q: nn.Module,
    module_f: nn.Module,
    inps_q: torch.Tensor,
    inps_f: torch.Tensor,
    kwargs: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """

    Args:
        block_q (nn.Module): The Transformer block to be quantized.
        block_f (nn.Module): The Transformer block containing full-precision weights.
        module_q (nn.Module): The layer to be quantized.
        module_f (nn.Module): The layer containing the full-precision weight.
        inps_q (torch.Tensor): The input activations for the quantized block.
        inps_f (torch.Tensor): The input activations for the full-precision block.
        kwargs (dict[str, torch.Tensor]): The keyword arguments for the forward pass.
        batch_size (int): The batch size for computation.
        device (torch.device): The device to use for computation.
        dtype (torch.dtype): Precision for activation products and accumulation.

    Returns:
        tuple[torch.Tensor, torch.Tensor, int]: The Hessian matrix, the
        cross-term matrix, and the total nsamples used to compute them.
    """

    # set input hook
    dest = {}

    def make_hook(name):
        def hook(module, inp, out):
            dest[name] = inp[0] if isinstance(inp, tuple) else inp

        return hook

    handlers = [
        module_q.register_forward_hook(make_hook("q")),
        module_f.register_forward_hook(make_hook("f")),
    ]

    # Initialize Hessian and cross-term matrix
    hidden_dim = module_q.in_features
    H = torch.zeros((hidden_dim, hidden_dim), device=device, dtype=dtype)
    C = torch.zeros((hidden_dim, hidden_dim), device=device, dtype=dtype)

    # compute Hessian and crossterm
    N = inps_q.size(0)
    nsamples = 0
    pli = kwargs.get(_PER_LAYER_INPUTS_KEY)

    # compute Hessian and crossterm in batches
    for first in range(0, N, batch_size):
        last = min(first + batch_size, N)
        bs = last - first
        batch_kwargs = expand_kwargs_batch(kwargs, bs)
        batch_kwargs = prepare_block_kwargs(batch_kwargs, block_q, pli, first, bs, device)

        _ = block_q(inps_q[first:last].to(device), **batch_kwargs)
        _ = block_f(inps_f[first:last].to(device), **batch_kwargs)

        x_q = dest["q"].view(-1, hidden_dim).to(dtype=dtype)
        x_f = dest["f"].view(-1, hidden_dim).to(dtype=dtype)

        tmp = x_q.size(0)

        H *= nsamples / (nsamples + tmp)
        C *= nsamples / (nsamples + tmp)
        nsamples += tmp

        # Scaling
        x_q_scaled = math.sqrt(2 / nsamples) * x_q
        x_f_scaled = math.sqrt(2 / nsamples) * x_f

        H += x_q_scaled.t() @ x_q_scaled
        C += (x_f_scaled - x_q_scaled).t() @ x_q_scaled

    for handler in handlers:
        handler.remove()

    return (H, C, nsamples)


@torch.no_grad()
def _compute_per_module_hessians(
    block: nn.Module,
    modules: list[nn.Module],
    inps: torch.Tensor,
    kwargs: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> dict[nn.Module, tuple[torch.Tensor, int] | None]:
    """Compute independent Hessians for each module via shared forward passes.

    Used for MoE expert layers where the standard cross-term computation
    is invalid (the router in quantized vs full-precision blocks may route
    different tokens to the same expert).  Each module gets its own Hessian
    built solely from the quantized block's activations, with products and
    accumulation performed in ``dtype``.

    Returns:
        Mapping from module to ``(hessian, nsamples)`` where ``nsamples`` is
        the number of tokens routed to that module, or ``None`` if the module
        received no tokens during calibration.
    """
    dest: dict[int, torch.Tensor] = {}

    def _make_hook(key):
        def hook(_, inp, __):
            dest[key] = inp[0] if isinstance(inp, tuple) else inp

        return hook

    handlers = [m.register_forward_hook(_make_hook(i)) for i, m in enumerate(modules)]

    hessians: dict[int, torch.Tensor] = {}
    nsamples: dict[int, int] = {}
    for i, m in enumerate(modules):
        dim = m.in_features
        hessians[i] = torch.zeros((dim, dim), device=device, dtype=dtype)
        nsamples[i] = 0

    N = inps.size(0)
    pli = kwargs.get(_PER_LAYER_INPUTS_KEY)

    for first in range(0, N, batch_size):
        last = min(first + batch_size, N)
        bs = last - first
        batch_kwargs = expand_kwargs_batch(kwargs, bs)
        batch_kwargs = prepare_block_kwargs(batch_kwargs, block, pli, first, bs, device)
        _ = block(inps[first:last].to(device), **batch_kwargs)

        for i, m in enumerate(modules):
            if i not in dest:
                continue
            x = dest[i].view(-1, m.in_features).to(dtype=dtype)
            tmp = x.size(0)
            if tmp == 0:
                continue
            hessians[i] *= nsamples[i] / (nsamples[i] + tmp)
            nsamples[i] += tmp
            x_scaled = math.sqrt(2 / nsamples[i]) * x
            hessians[i] += x_scaled.t() @ x_scaled

        dest.clear()

    for h in handlers:
        h.remove()

    return {
        modules[i]: ((hessians[i], nsamples[i]) if nsamples[i] > 0 else None)
        for i in range(len(modules))
    }


@torch.no_grad()
def _compute_block_mse(
    inps_q: torch.Tensor,
    inps_f: torch.Tensor,
    batch_size: int,
    device: torch.device | str,
) -> float:
    """Return the mean squared error between quantized and full-precision block outputs.

    Args:
        inps_q (torch.Tensor): Outputs of the quantized block.
        inps_f (torch.Tensor): Outputs of the full-precision block, same shape as ``inps_q``.
        batch_size (int): Number of samples moved to ``device`` at a time.
        device (torch.device | str): Device to compute on.

    Returns:
        float: The mean over all elements of the squared difference.
    """
    # Batch by batch on device: for 16-bit activations, F.mse_loss over the whole CPU tensors
    # would allocate fp32 copies of both and their difference, about six times one of them.
    # Not F.mse_loss per batch either: on CUDA it allocates two fp32 buffers of the batch's
    # size besides its inputs, while squaring a new difference in place needs one.
    # The subtraction stays out of place because .float() returns fp32 inputs as they are.
    squared_error_sum = 0.0
    for batch_q, batch_f in zip(inps_q.split(batch_size), inps_f.split(batch_size)):
        diff = batch_q.to(device).float() - batch_f.to(device).float()
        squared_error_sum += diff.square_().sum().item()
        # Rebinding diff would free it only after the next batch's tensors are allocated.
        del diff
    return squared_error_sum / inps_q.numel()


def _resolve_gptq_for_rtn_fallback(quantizer: Quantizer, module: nn.Module) -> Optional[GPTQ]:
    """Return the GPTQ instance to use for the no-tokens RTN fallback, if any.

    Plain ``GPTQ`` quantizers fall back directly. ``AutoBitQuantizer`` falls
    back too, but only when every child it assigned is a ``GPTQ`` (so the
    module's own resolved bits/groupsize/sym can be looked up), since
    ``AutoBitQuantizer`` itself has no such attributes.
    """
    if isinstance(quantizer, GPTQ):
        return quantizer
    if isinstance(quantizer, AutoBitQuantizer) and quantizer._all_children_gptq():
        return quantizer._module_to_quantizer.get(module)
    return None


def _rtn_fallback_result(module: nn.Module, quantizer: Quantizer, name: str) -> GPTQResult:
    """RTN-quantize a module with no calibration data, as a GPTQResult.

    Returning a GPTQResult (not RTNResult) lets the module flow through the
    same create_inference_layer / export path as calibrated GPTQ experts.
    """
    wbits = GPTQ.resolve_bits(name, quantizer.wbits, quantizer.mlp_wbits, quantizer.module_wbits)
    groupsize = GPTQ.resolve_groupsize(name, quantizer.groupsize, quantizer.mlp_groupsize)

    result_dict = run_rtn(module, wbits=wbits, groupsize=groupsize, sym=quantizer.sym)

    scales = result_dict["scale"]
    qzeros = result_dict["zero"]

    if groupsize != -1:
        # RTN's raw scale/zero are (out_features, num_groups); GPTQResult
        # expects (num_groups, out_features).
        scales = scales.T
        qzeros = qzeros.T

    return GPTQResult(
        dequantized_weight=result_dict["dequantized_weight"],
        wbits=wbits,
        groupsize=groupsize,
        actorder=False,
        sym=quantizer.sym,
        qweight=result_dict["quantized_weight"],
        scales=scales,
        qzeros=qzeros,
        perm=None,
    )


@torch.no_grad()
def run_quantize_with_qep_arch(
    model_config: ModelConfig,
    quantizer: Quantizer,
    qep_config: QEPConfig,
    calibration_config: CalibrationConfig,
    *,
    report_progress: bool = True,
) -> None:
    """Run architecture-aware quantization with QEP.

    Exploits model structure to avoid redundant forward passes.
    For example, in Llama-like architectures, Q/K/V projections in the
    same attention block share the same input activations, so the
    activation capture can be performed once per block instead of once
    per layer.

    Processed transformer blocks of the loaded model are released to the meta
    device, except that every processed block is copied back to the CPU if blocks
    share submodules, parameters or buffers, and so is each block that holds PyTorch
    quantized, named or MKLDNN tensors or nested tensors with the strided layout, which
    cannot be moved to the meta device. A caller that holds the model finds the released
    blocks on the meta device after this call.

    Args:
        model_config (ModelConfig): Model configuration for loading the model
            and tokenizer.
        quantizer (Quantizer): The quantizer to use.
        qep_config (QEPConfig): Configuration for QEP
            (percdamp, perccorr, exclude_layer_keywords).
        calibration_config (CalibrationConfig): Calibration parameters.
        report_progress (bool): When True, log ``[progress]`` with ETA per target layer.

    """

    # TODO: Parameterize when necessary
    batch_size = 16

    model = model_config.load_model(device_map="cpu")
    tokenizer = model_config.load_tokenizer()
    device = qep_config.device

    model_inputs = prepare_calibration_dataset(
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        calibration_config=calibration_config,
        model=model,
        logger=logger,
    )

    # Setup the quantizer
    quantizer.setup(model)

    # 1. Prepare transformer blocks and their inputs
    blocks, inps_q, kwargs = get_blocks_and_inputs(model, model_inputs, batch_size)

    inps_f = inps_q.clone()
    kwargs = move_kwargs_to_device(kwargs, device)

    # Copy processed blocks back instead when blocks share a submodule or tensors: a shared
    # submodule moved to meta with its first block would leave the later blocks without its
    # data, also one that registers its tensors only in its forward pass, and so would a shared
    # parameter under torch.__future__.set_swap_module_params_on_conversion(True).
    should_release_processed_blocks = not blocks_share_submodules_or_tensors(blocks)
    if not should_release_processed_blocks:
        logger.info(
            "Transformer blocks share submodules, parameters or buffers, so processed blocks "
            "are copied back to the CPU instead of being released to the meta device."
        )

    logger.info("Quantizing the model using %s", quantizer.name)

    # Build set of remaining target names for early termination.
    # Restrict to modules that actually reside within the language-model blocks so
    # that VLM vision-encoder layers (registered by quantizer.setup but unreachable
    # via the block loop) do not prevent early termination.
    block_modules = {m for block in blocks for m in block.modules()}
    remaining_targets = {
        name for module, name in quantizer.module_to_name.items() if module in block_modules
    }

    progress = None
    if report_progress:
        progress = QuantizationProgressTracker(
            logger,
            len(remaining_targets),
            "QEP",
        )

    # 2. For each target transformer block, perform the following sequentially
    for block_idx, block in enumerate(blocks):

        logger.debug(
            "Processing : %2d-th Transformer Block -------------------------------------------------",
            block_idx + 1,
        )

        # Early termination: stop once all target layers are quantized
        if not remaining_targets:
            logger.info("All target layers quantized -- skipping remaining blocks.")
            break

        block_q = block.to(device)
        block_f = copy.deepcopy(block_q)

        groups_q = make_grouped_module(block_q, inps_q, kwargs, device)

        # Build name→module map for block_f, then align groups_f to
        # groups_q by module name.  Using make_grouped_module on
        # block_f independently can produce a different group ordering
        # because tensor identity (used for grouping) is
        # non-deterministic across deepcopy + forward.
        name_to_module_f = {
            name: mod for name, mod in block_f.named_modules() if isinstance(mod, nn.Linear)
        }
        name_to_module_q = {
            name: mod for name, mod in block_q.named_modules() if isinstance(mod, nn.Linear)
        }
        groups_f = [
            [
                name_to_module_f[next(n for n, m2 in name_to_module_q.items() if m2 is m)]
                for m in gq
            ]
            for gq in groups_q
        ]

        # Partition groups into regular and MoE-expert groups.
        # Expert layers need per-module Hessians because MoE routing
        # produces different token subsets in block_q vs block_f.
        regular_pairs: list[tuple[list, list]] = []
        expert_modules_q: list[nn.Module] = []

        for group_q, group_f in zip(groups_q, groups_f):
            targets = [m for m in group_q if m in quantizer.module_to_name]
            if not targets:
                continue
            is_expert = any(".experts." in quantizer.module_to_name[m] for m in targets)
            if is_expert:
                expert_modules_q.extend(targets)
            else:
                regular_pairs.append((group_q, group_f))
        # make_grouped_module records a Linear on every call, and the expert loop below pops each
        # Hessian, so a Linear listed twice would raise KeyError.
        expert_modules_q = list(dict.fromkeys(expert_modules_q))

        # make_grouped_module only sees modules whose forward hook fired for
        # its single calibration sample, so unrouted experts are missing
        # from every group above. Add them here so _compute_per_module_hessians
        # below computes their Hessian from the full calibration set instead
        # of skipping them outright.
        captured_experts = set(expert_modules_q)
        recovered = 0
        for _, module in block_q.named_modules():
            if not isinstance(module, nn.Linear) or module in captured_experts:
                continue
            name = quantizer.module_to_name.get(module)
            if name is None or ".experts." not in name:
                continue
            expert_modules_q.append(module)
            captured_experts.add(module)
            recovered += 1
        if recovered:
            logger.info(
                "Recovered %d expert module(s) missed by single-sample "
                "grouping; computing their Hessians from the full "
                "calibration set",
                recovered,
            )

        # 3. Process regular (non-expert) groups with full QEP
        for group_q, group_f in regular_pairs:

            logger.debug(
                "Processing group of layers: %s",
                ", ".join([quantizer.module_to_name.get(m, "N/A") for m in group_q]),
            )

            # 3-1. compute hessian and cross-term matrix
            H, delta_hatX, nsamples_arch = compute_hessian_and_crossterm(
                block_q,
                block_f,
                group_q[0],
                group_f[0],
                inps_q,
                inps_f,
                kwargs,
                batch_size,
                device,
                dtype=quantizer.hessian_dtype,
            )

            # 3-2, For each module in the group, perform weight correction and quantization
            for module in group_q:

                # Skip layers not registered for quantization
                if module not in quantizer.module_to_name:
                    logger.info("Skipping layer (not in quantization targets)")
                    continue

                name = quantizer.module_to_name[module]

                # Determine whether to apply weight correction (QEP).
                # Layers matching exclude_layer_keywords are quantized
                # but without error-propagation weight correction.
                # Note: hessian is always passed because it is needed for
                # quantization itself (e.g., GPTQ uses it via flag_hessian).
                exclude = any(kw in name for kw in qep_config.exclude_layer_keywords)
                layer_delta = None if exclude else delta_hatX.clone()

                logger.debug(
                    "Processing layer: %s %s=================================================",
                    name,
                    "(no weight correction) " if exclude else "",
                )

                # Quantize the weights of the target layer
                quantizer.quantize_with_qep(
                    module,
                    quant_input_activation=None,
                    original_input_activation=None,
                    percdamp=qep_config.percdamp,
                    perccorr=qep_config.perccorr,
                    hessian=H.clone(),
                    delta_hatX=layer_delta,
                    nsamples=(
                        nsamples_arch if quantizer.flag_nsamples or quantizer.flag_xtx else None
                    ),
                )

                # Update the weights of the target layer
                try:
                    dtype = module.weight.data.dtype
                    module.weight.data = (
                        quantizer.results[name].compute_dequantized_weight().to(device).to(dtype)
                    )
                except (ValueError, NotImplementedError):
                    logger.error(
                        "Failed to compute dequantized weight for %s. "
                        "Keeping original weights.",
                        name,
                    )
                remaining_targets.discard(name)
                if progress is not None:
                    progress.step_complete(f"{name}, no weight correction" if exclude else name)

        # 4. Process MoE expert layers with per-module Hessians (no cross-term)
        if expert_modules_q:
            logger.info(
                "Computing per-expert Hessians for %d MoE expert layers "
                "(weight correction disabled for expert layers)",
                len(expert_modules_q),
            )
            expert_hessians = _compute_per_module_hessians(
                block_q,
                expert_modules_q,
                inps_q,
                kwargs,
                batch_size,
                device,
                dtype=quantizer.hessian_dtype,
            )
            for module_q in expert_modules_q:
                name = quantizer.module_to_name[module_q]
                # Pop instead of indexing, and del below: otherwise the dict and the loop
                # variables keep this block's expert Hessians on the device into the next block.
                entry = expert_hessians.pop(module_q)
                if entry is None:
                    fallback_quantizer = _resolve_gptq_for_rtn_fallback(quantizer, module_q)
                    if fallback_quantizer is not None:
                        logger.warning(
                            "Expert layer %s received no tokens during "
                            "calibration; falling back to RTN so it stays "
                            "quantized like its sibling experts",
                            name,
                        )
                        quantizer.results[name] = _rtn_fallback_result(
                            module_q, fallback_quantizer, name
                        )
                    else:
                        logger.warning(
                            "Expert layer %s received no tokens during calibration; skipping",
                            name,
                        )
                        remaining_targets.discard(name)
                        if progress is not None:
                            progress.step_complete(f"{name}, skipped: no tokens")
                        continue
                else:
                    H, nsamples_expert = entry
                    logger.debug(
                        "Processing layer: %s (no weight correction) =================================================",
                        name,
                    )
                    quantizer.quantize_with_qep(
                        module_q,
                        quant_input_activation=None,
                        original_input_activation=None,
                        percdamp=qep_config.percdamp,
                        perccorr=qep_config.perccorr,
                        hessian=H,
                        delta_hatX=None,
                        nsamples=(
                            nsamples_expert
                            if quantizer.flag_nsamples or quantizer.flag_xtx
                            else None
                        ),
                    )
                    del H, entry
                try:
                    dtype = module_q.weight.data.dtype
                    module_q.weight.data = (
                        quantizer.results[name].compute_dequantized_weight().to(device).to(dtype)
                    )
                except (ValueError, NotImplementedError):
                    logger.error(
                        "Failed to compute dequantized weight for %s. "
                        "Keeping original weights.",
                        name,
                    )
                remaining_targets.discard(name)
                if progress is not None:
                    progress.step_complete(name)

        # forward input to the next block
        inps_q = forward_input(inps_q, block_q, kwargs, batch_size, device, inplace=True)
        inps_f = forward_input(inps_f, block_f, kwargs, batch_size, device, inplace=True)

        mse = _compute_block_mse(inps_q, inps_f, batch_size, device)
        logger.info("Block %d MSE: %.6e", block_idx + 1, mse)

        # Check the tensors before moving to meta instead of catching the error: when
        # .to("meta") fails on one, part of the block may already be on meta.
        if should_release_processed_blocks and not block_holds_tensors_unmovable_to_meta(block_q):
            # Release rather than block_q.cpu(): host copies of the processed blocks would
            # pile up in host memory until the end of the run.
            block_q.to("meta")
        else:
            block_q.cpu()
        empty_cache(device)

    quantizer.execute_post_processing()
