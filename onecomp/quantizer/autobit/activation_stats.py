"""

Copyright 2025-2026 Fujitsu Ltd.

Author: Akihiro Yoshida

"""

from collections.abc import Generator
from contextlib import contextmanager
from logging import Logger
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from onecomp.utils.blockwise import (
    backward_input,
    forward_input,
    get_blocks_and_inputs,
    move_kwargs_to_device,
)
from onecomp.utils.device import empty_cache, get_default_device

if TYPE_CHECKING:
    from onecomp.calibration import CalibrationConfig


def _find_head_modules(model, blocks):
    """Find the norm layer and lm_head that follow the transformer blocks.

    Walks the module tree to locate the parent of blocks, then looks
    for known attribute names used by common HuggingFace architectures.

    Returns:
        tuple[nn.Module, nn.Module]: (norm, lm_head)

    """
    parent = None
    for name, module in model.named_modules():
        if module is blocks:
            parent_name = name.rpartition(".")[0]
            parent = model.get_submodule(parent_name) if parent_name else model
            break

    norm = None
    for attr in ("norm", "final_layer_norm", "ln_f"):
        norm = getattr(parent, attr, None)
        if norm is not None:
            break

    lm_head = None
    for attr in ("lm_head", "embed_out", "output"):
        lm_head = getattr(model, attr, None)
        if lm_head is not None:
            break

    return norm, lm_head


def _map_candidates_to_blocks(blocks, candidates):
    """Map each candidate (name, module) to its parent block index."""
    module_to_block = {}
    for idx, block in enumerate(blocks):
        for m in block.modules():
            module_to_block[m] = idx

    block_to_candidates = {}
    for name, module in candidates:
        idx = module_to_block.get(module)
        if idx is not None:
            block_to_candidates.setdefault(idx, []).append((name, module))
    return block_to_candidates


def _is_kv_shared_block(block):
    """Return True if the block reuses KV states from an earlier layer."""
    attn = getattr(block, "self_attn", None)
    return getattr(attn, "is_kv_shared_layer", False)


def collect_activation_stats_blockwise(
    model: nn.Module,
    candidates: list[tuple[str, nn.Module]],
    calibration_config: "CalibrationConfig",
    *,
    use_curvature_b: bool = True,
    batch_size: int = 16,
    device: torch.device | str | None = None,
    logger: Logger | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]:
    """Collect the diagonals of the Gram and curvature matrices via block-wise processing.

    Each block, and the final norm and lm_head for the curvature, is on ``device`` only
    while it is processed. For a model loaded on the CPU, plain parameters then hold their
    original CPU tensors again; other parameters, such as tensor subclasses, and tensors
    that a module's own ``_apply`` moves come back as CPU copies. Registered buffers are
    copied back to the CPU with any updates made during processing.

    Args:
        model (nn.Module): Causal LM to collect statistics for.
        candidates (list[tuple[str, nn.Module]]): (name, Linear) pairs to collect for.
        calibration_config (CalibrationConfig): Calibration data settings.
        use_curvature_b (bool): Also collect the curvature (output-gradient) diagonal.
        batch_size (int): Number of samples per block forward/backward.
        device (torch.device | str | None): Compute device. Defaults to
            ``get_default_device()``.
        logger (Logger | None): Logger for progress messages.

    Returns:
        tuple[dict[str, torch.Tensor], dict[str, torch.Tensor | None]]: (a_diag, b_diag)
        keyed by candidate name. ``b_diag`` values are None when
        ``use_curvature_b`` is False.
    """
    from transformers import AutoTokenizer

    from onecomp.calibration import prepare_calibration_dataset

    if device is None:
        device = get_default_device()

    original_device = next(model.parameters()).device
    if original_device.type != "cpu":
        if logger:
            logger.info("Moving model to CPU for block-wise activation collection")
        model.to("cpu")
        empty_cache(original_device)

    model_id = getattr(model.config, "_name_or_path", None)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    calib_data = prepare_calibration_dataset(
        tokenizer=tokenizer,
        device=torch.device("cpu"),
        calibration_config=calibration_config,
        model=model,
    )

    num_samples = calibration_config.num_calibration_samples
    actual_samples = min(num_samples, calib_data["input_ids"].shape[0])
    model_inputs = {k: v[:actual_samples] for k, v in calib_data.items()}

    blocks, inps, kwargs = get_blocks_and_inputs(model, model_inputs, batch_size)
    kwargs = move_kwargs_to_device(kwargs, device)
    block_to_candidates = _map_candidates_to_blocks(blocks, candidates)

    a_accum = {}
    b_accum = {}
    counts = {}
    for name, module in candidates:
        d_in = module.weight.shape[1]
        d_out = module.weight.shape[0]
        a_accum[name] = torch.zeros(d_in, dtype=torch.float64)
        counts[name] = 0
        if use_curvature_b:
            b_accum[name] = torch.zeros(d_out, dtype=torch.float64)

    if logger:
        tag = "Gram + Curvature" if use_curvature_b else "Gram only"
        logger.info(
            "Block-wise activation stats (%s): %d samples, seqlen=%d, " "%d blocks, %d layers",
            tag,
            actual_samples,
            calibration_config.max_length,
            len(blocks),
            len(candidates),
        )

    # Collect a_diag
    saved_inps = [inps]

    for block_idx, block in enumerate(blocks):

        with _move_temporarily(block, device=device):
            hooks = []
            for name, module in block_to_candidates.get(block_idx, []):
                hooks.append(module.register_forward_hook(_make_fwd_hook(name, a_accum, counts)))

            inps = forward_input(inps, block, kwargs, batch_size, device)
            saved_inps.append(inps)

            for h in hooks:
                h.remove()
        empty_cache(device)

    # Collect b_diag
    if use_curvature_b:
        norm, lm_head = _find_head_modules(model, blocks)
        if norm is None or lm_head is None:
            raise RuntimeError(
                "Cannot compute curvature: "
                f"norm={'found' if norm else 'NOT found'}, "
                f"lm_head={'found' if lm_head else 'NOT found'}. "
                "The model may use non-standard module names. "
                "Set use_curvature_b=False to skip curvature estimation."
            )
        input_ids = model_inputs["input_ids"]

        grad = _compute_loss_grad(
            saved_inps[-1],
            norm,
            lm_head,
            input_ids,
            device,
        )

        for block_idx in range(len(blocks) - 1, -1, -1):
            block = blocks[block_idx]

            with _move_temporarily(block, device=device):
                orig_grad_flags = {}
                for p in block.parameters():
                    orig_grad_flags[p] = p.requires_grad
                    p.requires_grad_(True)

                hooks = []
                for name, module in block_to_candidates.get(block_idx, []):
                    hooks.append(module.register_full_backward_hook(_make_bwd_hook(name, b_accum)))

                grad = backward_input(
                    saved_inps[block_idx],
                    block,
                    grad,
                    kwargs,
                    batch_size,
                    device,
                )

                for p, flag in orig_grad_flags.items():
                    p.requires_grad_(flag)
                for h in hooks:
                    h.remove()
            empty_cache(device)

    a_diag = {}
    b_diag = {}
    for name in a_accum:
        cnt = max(counts[name], 1)
        a_diag[name] = (a_accum[name] / cnt).float()
        if use_curvature_b:
            b_diag[name] = (b_accum[name] / cnt).float()
        else:
            b_diag[name] = None

    if original_device.type != "cpu":
        if logger:
            logger.info("Restoring model to %s", original_device)
        model.to(original_device)
        empty_cache(original_device)

    return a_diag, b_diag


@contextmanager
def _move_temporarily(
    *modules: nn.Module, device: torch.device | str
) -> Generator[None, None, None]:
    """Move CPU ``modules`` to ``device`` for the ``with`` body, then back to the CPU.

    Plain ``nn.Parameter`` objects get their original tensors back, and gradients and
    buffers are copied back as ``module.cpu()`` does, so buffers that the body replaced,
    updated or added are kept. Other parameters, such as tensor subclasses, and tensors
    that a module's own ``_apply`` moves come back as the copies that ``module.cpu()``
    makes. This also happens when moving or the body raises; the exception propagates,
    unless putting back raises too. A plain parameter that ``modules`` share, also through
    a shared submodule, is put back too, and no registration hooks run. Parameters that the
    body registers may stay on ``device``.

    Args:
        *modules (nn.Module): Modules on the CPU.
        device (torch.device | str): Device for the body.

    Yields:
        None
    """
    # Not module.cpu() for plain parameters: it makes new host copies, turning mmap-backed
    # weights into anonymous memory. They are recorded before any module moves, or one shared
    # by two modules would be recorded on the device. Gradients too: under the overwrite and
    # swap flags, a move that fails at a gradient leaves the registered parameter without it.
    has_special_parameter = False
    params = []
    for owner in _list_unique_submodules(modules):
        for name, param in owner.named_parameters(recurse=False, remove_duplicate=False):
            # Other parameters are left to module.cpu(): putting .data back misses the inner
            # tensors of a tensor subclass. Checked before the move, as under the overwrite and
            # swap flags, moving may turn a Parameter subclass into a plain Parameter.
            if type(param) is nn.Parameter:
                params.append((owner, name, param, param.data, param.grad))
            else:
                has_special_parameter = True
    moved = False
    try:
        # Inside the try: a move that fails halfway would leave the modules split between the
        # devices.
        for module in modules:
            module.to(device)
        moved = True
        yield
    finally:
        try:
            # Also for a module's own _apply, defined on its class or set on the instance, which
            # may move tensors that are not registered. Listed again: forward may add such a
            # submodule.
            if has_special_parameter or any(
                type(owner)._apply is not nn.Module._apply or "_apply" in vars(owner)
                for owner in _list_unique_submodules(modules)
            ):
                for module in modules:
                    module.cpu()
        finally:
            # After module.cpu(): it copies the plain parameters, or replaces them under the
            # overwrite flag.
            for owner, name, param, original_data, original_grad in params:
                # Not param.grad after a move: under the overwrite flag, to() registers a new
                # parameter, and the body's backward fills that one.
                grad = owner._parameters[name].grad if moved else original_grad
                param.data = original_data
                param.grad = None if grad is None else grad.cpu()
                # Not setattr: it runs the global registration hooks, which may replace the
                # parameter.
                owner._parameters[name] = param
            # Copies, not the original buffers: forward may replace or update one, such as a
            # rotary cache extended for a longer input along with its recorded length. Listed
            # again: forward may add a submodule that holds buffers.
            for owner in _list_unique_submodules(modules):
                for name, buffer in list(
                    owner.named_buffers(recurse=False, remove_duplicate=False)
                ):
                    owner._buffers[name] = buffer.cpu()


def _list_unique_submodules(modules: tuple[nn.Module, ...]) -> list[nn.Module]:
    """Return ``modules`` and their submodules, each once, in ``Module.modules()`` order."""
    return list(dict.fromkeys(submodule for module in modules for submodule in module.modules()))


def _make_fwd_hook(key, A_accum, counts):
    def hook(_mod, inp, _out):
        x = inp[0].detach().float()
        x_flat = x.reshape(-1, x.shape[-1])
        A_accum[key].add_((x_flat**2).sum(dim=0).cpu().double())
        counts[key] += x_flat.shape[0]

    return hook


def _make_bwd_hook(key, B_accum):
    def hook(_mod, _grad_in, grad_out):
        g = grad_out[0]
        if g is None:
            return
        g = g.detach().float()
        g_flat = g.reshape(-1, g.shape[-1])
        B_accum[key].add_((g_flat**2).sum(dim=0).cpu().double())

    return hook


def _compute_loss_grad(
    final_hidden: torch.Tensor,
    norm: nn.Module,
    lm_head: nn.Module,
    input_ids: torch.Tensor,
    device: torch.device | str,
) -> torch.Tensor:
    """Return the gradient of the next-token loss w.r.t. the last block's output.

    Args:
        final_hidden (torch.Tensor): Output of the last block, (num_samples, seq_len, hidden).
        norm (nn.Module): Final norm applied before ``lm_head``.
        lm_head (nn.Module): Output projection to the vocabulary.
        input_ids (torch.Tensor): Token ids, (num_samples, seq_len).
        device (torch.device | str): Compute device.

    Returns:
        torch.Tensor: Gradient with the shape of ``final_hidden``, on the CPU.
    """
    all_grads = []

    # One call for both: separate calls would record a parameter that they share after the
    # first move, and an nn.ModuleList of both would run the global module registration hooks.
    with _move_temporarily(norm, lm_head, device=device):
        for i in range(final_hidden.shape[0]):
            out_i = final_hidden[i : i + 1].to(device)
            out_i = out_i.detach().requires_grad_(True)
            ids_i = input_ids[i : i + 1].to(device)

            with torch.enable_grad():
                normed = norm(out_i)
                logits = lm_head(normed)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = ids_i[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
                # autograd.grad rather than loss.backward(): backward() would also fill
                # norm.weight.grad and lm_head.weight.grad, which nothing reads or frees.
                (grad_i,) = torch.autograd.grad(loss, out_i)

            all_grads.append(grad_i.cpu())

    empty_cache(device)

    return torch.cat(all_grads)
