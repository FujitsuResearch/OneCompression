"""

Copyright 2025-2026 Fujitsu Ltd.

Author: Keiji Kimura

"""

import glob
import json
import os
import re
from logging import getLogger
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from .quantizer.dbf.config import resolve_dbf_layer_bits
from .quantizer.dbf.dbf_layer import DoubleBinaryLinear
from .quantizer.gptq.config import resolve_gptq_layer_group_size, resolve_gptq_layer_wbits
from .quantizer.gptq.gptq_layer import GPTQLinear
from .quantizer.mdbf.config import resolve_mdbf_layer_bits, resolve_mdbf_paths
from .quantizer.mdbf.mdbf_layer import MDBFLinear, MultipathMDBFLinear
from .quantizer.onebit.onebit_layer import OneBitLinear
from .utils.device import get_default_device
from .utils.dtype import needs_bfloat16
from .utils.lora import LORA_ADAPTER_SUBDIR
from .utils.quant_config import get_quant_param, validate_quant_config
from .utils.unfuse_moe import unfuse_moe_experts

logger = getLogger(__name__)

_LOAD_STRATEGIES = ("auto", "streaming", "legacy")


class StreamingUnsupportedError(ValueError):
    """Raised by ``load_strategy="streaming"`` for a checkpoint that needs the legacy loader.

    Args:
        reason: Human-readable cause, not meant to be matched in code.

    Attributes:
        reason: The cause given at construction.
    """

    def __init__(self, reason: str) -> None:
        # The message prefix is added in __str__ so that args stays (reason,)
        # and the exception pickles unchanged.
        super().__init__(reason)
        self.reason = reason

    def __str__(self) -> str:
        return f"load_strategy='streaming' cannot load this checkpoint: {self.reason}"


class QuantizedModelLoader:
    """Loader for quantized models saved by onecomp (GPTQ, DBF, OneBit, etc.)."""

    @classmethod
    def load_quantized_model(
        cls,
        save_directory: str,
        *,
        torch_dtype: Optional[torch.dtype] = None,
        device_map: Optional[str] = "auto",
        trust_remote_code: bool = True,
        local_files_only: bool = True,
        load_strategy: str = "auto",
    ) -> Tuple[Any, Any]:
        """Load a quantized model and tokenizer from a safetensors directory.

        The directory must contain:
        - config.json (with quantization_config)
        - tokenizer files
        - model.safetensors (quantized layers: qweight/scales for GPTQ, scaling0/bp for DBF)

        Quantization parameters (quant_method, bits, group_size, etc.) are read from
        config.json and quantized layers are reconstructed directly from the safetensors
        state_dict. No quantization_results.pt is needed.

        If the directory additionally contains a PEFT-format LoRA adapter
        sidecar (``adapter_model.safetensors`` + ``adapter_config.json``), the
        matching ``GPTQLinear`` layers are automatically re-wrapped with
        ``LoRAGPTQLinear`` populated from the sidecar. This lets
        ``runner.save_quantized_model`` → ``load_quantized_model`` round-trip
        models produced by a LoRA post-process such as ``PostProcessLoraSFT``.

        For legacy models saved via ``torch.save`` (``.pt`` format), use
        :meth:`load_quantized_model_pt` instead.

        GPTQ and mixed GPTQ checkpoints of Qwen3 and Llama models without
        rotation or a LoRA sidecar, placed on CPU or on a single CUDA device,
        are streamed: the load is planned from the safetensors headers and the
        tensors are then read one at a time onto their final device, without a
        dense copy of the model in host memory. ``load_strategy`` decides what
        happens to other checkpoints.

        Args:
            save_directory: Path to the saved model directory.
            torch_dtype: Model dtype (default: torch.float16).
            device_map: Device placement (default: "auto").
                Set to ``None`` or ``""`` to leave the model on CPU.
            trust_remote_code: Passed to from_pretrained.
            local_files_only: Passed to from_pretrained.
            load_strategy: ``"auto"`` streams supported checkpoints and loads
                the others with the legacy loader after a warning.
                ``"streaming"`` raises :class:`StreamingUnsupportedError` for
                the others instead. ``"legacy"`` always uses the legacy
                loader, which needs host RAM for a dense copy of the model
                plus the checkpoint.

        Returns:
            (model, tokenizer)

        Raises:
            FileNotFoundError: If ``save_directory`` or its ``config.json``
                is missing.
            ValueError: If ``quantization_config`` is missing or not a dict, or
                lacks the required ``quant_method`` /
                ``modules_in_block_to_quantize`` keys.  Validated by the same
                :func:`onecomp.utils.quant_config.validate_quant_config` used by
                the save path, so saving and loading enforce identical required
                keys and raise the same exception type.  Also raised if
                ``load_strategy`` is not ``"auto"``, ``"streaming"`` or
                ``"legacy"``.
            StreamingUnsupportedError: If ``load_strategy="streaming"`` and the
                checkpoint cannot be streamed. Raised before any tensor value
                is read.

        Example:
            >>> model, tokenizer = QuantizedModelLoader.load_quantized_model("./tinyllama_gptq3")
        """
        if not (isinstance(load_strategy, str) and load_strategy in _LOAD_STRATEGIES):
            raise ValueError(
                f"load_strategy must be one of {_LOAD_STRATEGIES}, got {load_strategy!r}"
            )
        if load_strategy == "legacy":
            logger.info("Loading %s with the legacy loader", save_directory)
        else:
            # Imported here because the streaming module imports this one.
            from .quantized_model_loader_streaming import (
                StreamingUnsupported,
                materialize,
                plan_streaming_load,
            )

            save_directory = os.path.abspath(save_directory)
            if not os.path.isdir(save_directory):
                raise FileNotFoundError(f"Saved model directory not found: {save_directory}")
            config_dict, quant_config = cls._load_config_and_quant_config(save_directory)
            plan = plan_streaming_load(
                save_directory, config_dict, quant_config, torch_dtype, device_map
            )
            if not isinstance(plan, StreamingUnsupported):
                logger.info("Loading %s with the streaming loader", save_directory)
                model = materialize(plan)
                cls._load_generation_config(model, save_directory)
                tokenizer = AutoTokenizer.from_pretrained(
                    save_directory,
                    local_files_only=local_files_only,
                )
                model.config.quantization_config = quant_config
                return model, tokenizer
            if load_strategy == "streaming":
                raise StreamingUnsupportedError(plan.reason)
            logger.warning(
                "Cannot stream %s (%s); falling back to the legacy loader, which needs host "
                "RAM for a dense copy of the model plus the checkpoint",
                save_directory,
                plan.reason,
            )
        return cls._load_quantized_model_legacy(
            save_directory,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

    @classmethod
    def _load_quantized_model_legacy(
        cls,
        save_directory: str,
        *,
        torch_dtype: Optional[torch.dtype] = None,
        device_map: Optional[str] = "auto",
        trust_remote_code: bool = True,
        local_files_only: bool = True,
    ) -> tuple[Any, Any]:
        """Load using the original dense construction and whole-checkpoint path.

        Args:
            save_directory: Saved model directory.
            torch_dtype: Requested model dtype.
            device_map: Existing automatic placement request, or CPU retention.
            trust_remote_code: Retained for compatibility with the public API.
            local_files_only: Restrict tokenizer loading to local files.

        Returns:
            The loaded model and tokenizer.

        Raises:
            FileNotFoundError: If the directory or required files are missing.
            ValueError: If the quantization configuration is invalid.
            RuntimeError: If model weights cannot be restored.
        """
        save_directory = os.path.abspath(save_directory)
        if not os.path.isdir(save_directory):
            raise FileNotFoundError(f"Saved model directory not found: {save_directory}")

        config_dict, quant_config = cls._load_config_and_quant_config(save_directory)
        if needs_bfloat16(save_directory):
            torch_dtype = torch.bfloat16
        model = cls._build_empty_model_from_config(
            config_dict, torch_dtype,
            save_directory=save_directory,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

        # Load state_dict from safetensors
        state_dict = cls._load_state_dict_from_dir(save_directory)

        # Decide, from the checkpoint alone, whether the empty model must be
        # unfused into per-expert nn.Linear modules.  This must happen before
        # _remap_state_dict_keys so remapping aligns checkpoint keys against the
        # unfused module paths; fused-MoE checkpoints (e.g. gpt-oss) keep the
        # fused 3D parameters and skip unfuse.
        from .utils.unfuse_moe import (
            _checkpoint_uses_fused_moe,
            _expand_deduped_moe_keys,
        )

        if _checkpoint_uses_fused_moe(state_dict):
            if any(k.endswith("$") for k in state_dict):
                state_dict = _expand_deduped_moe_keys(state_dict, model)
                logger.info("Expanded legacy deduped MoE keys for load")
            else:
                logger.info("Loading fused MoE expert tensors (skipping unfuse)")
        elif unfuse_moe_experts(model, logger):
            logger.info("Unfused MoE expert tensors for quantized model load")

        # Replace quantized layers first. This resolves every quantizer's
        # tensor state by layer prefix while the model still exposes the
        # original empty Linear modules.
        state_dict = cls._replace_quantized_layers(model, state_dict, quant_config)

        # Align remaining checkpoint keys with the model built from config.
        # Quantized keys now already use the actual module prefix, so this
        # generic remap only handles non-quantized parameters and buffers.
        state_dict = cls._remap_state_dict_keys(state_dict, model)

        # Load all weights (quantized + non-quantized) in one go.  strict=False
        # is intentional because some wrapper-only components may be absent, but
        # critical language-model and quantized-buffer mismatches must fail fast.
        incompat = model.load_state_dict(state_dict, strict=False, assign=True)
        cls._retie_lm_head_if_needed(model, incompat)

        # Safety net: ``load_state_dict(..., assign=True)`` only replaces
        # parameters whose key in the checkpoint exactly matches the model's
        # ``named_parameters`` path.  For some VLMs (e.g. Cohere2Vision's
        # ``multi_modal_projector``) the path prefix differs between the
        # checkpoint and the model class produced by ``from_config``, so a
        # subset of params silently keeps the empty-model dtype.  Together
        # with the config-based dtype default in
        # ``_build_empty_model_from_config`` this normalises any remaining
        # fp16 tensors of non-quantized modules to ``target_dtype``.  fp32
        # params (e.g. fp32 LayerNorm in mixed-precision models) are left
        # untouched, and quantized layers are skipped so that GPTQ scales
        # and similar fp16 metadata are preserved.
        target_dtype = (
            torch_dtype if torch_dtype is not None else cls._resolve_dtype_from_config(config_dict)
        )
        if target_dtype is None:
            target_dtype = torch.float16
        converted = cls._cast_fp16_to_target_dtype(model, target_dtype)
        if converted:
            logger.info(
                "Cast %d non-quantized fp16 tensor(s) to %s: %s",
                len(converted),
                target_dtype,
                converted,
            )

        cls._assert_quantized_modules_loaded(model)

        cls._load_generation_config(model, save_directory)
        from .utils.unfuse_moe import _cast_fused_moe_parameters, _purge_orphan_parameters

        _purge_orphan_parameters(model)
        _cast_fused_moe_parameters(model, target_dtype)

        # Register Hadamard hooks for rotation-preprocessed models
        if quant_config.get("rotated", False):
            from .pre_process.rotation_utils import (
                collect_down_proj_types,
                register_online_hadamard_hooks,
            )

            fp32_had = quant_config.get("fp32_had", False)
            down_proj_types = collect_down_proj_types(model)

            hooks = register_online_hadamard_hooks(
                model,
                layers_cls=down_proj_types,
                fp32_had=fp32_had,
            )
            logger.info(
                "Registered Hadamard pre-hooks on %d down_proj layers (fp32_had=%s)",
                len(hooks),
                fp32_had,
            )

        # Re-apply LoRA adapter from PEFT-format sidecar if present.
        # This must run while the model is still on CPU, before dispatch_model,
        # so LoRA wrappers are included in the device map traversal below.
        cls._apply_lora_adapters_from_sidecar(model, save_directory)

        # Device placement
        if device_map:
            try:
                from accelerate import dispatch_model, infer_auto_device_map

                device_map_resolved = infer_auto_device_map(model)
                model = dispatch_model(model, device_map=device_map_resolved)
            except ImportError:
                model = model.to(get_default_device())

        tokenizer = AutoTokenizer.from_pretrained(
            save_directory,
            local_files_only=local_files_only,
        )

        # _build_empty_model_from_config removes quantization_config before
        # constructing the HF config.  Reattach it so callers can refine and
        # re-save a loaded quantized model without separately reading config.json.
        model.config.quantization_config = quant_config

        return model, tokenizer

    @classmethod
    def load_quantized_model_pt(
        cls,
        save_directory: str,
        *,
        device_map: Optional[str] = "auto",
        local_files_only: bool = True,
        allow_unsafe_deserialization: bool = False,
    ) -> Tuple[Any, Any]:
        """Load a quantized model and tokenizer saved as a PyTorch .pt file.

        Use this method to load models saved by
        :meth:`Runner.save_quantized_model_pt`, which preserves custom
        module types (e.g. ``LoRAGPTQLinear`` from LoRA post-processing).

        .. note::
            This ``.pt`` path is intended for **research and development**
            use only -- for example, to rapidly experiment with a new
            post-process before it has a safetensors-compatible
            :meth:`load_quantized_model` implementation. It is **not
            recommended** for general or production use, both because of
            the unsafe-deserialization risk described below and because
            the ``.pt`` format is not HF-compatible. Prefer the
            safetensors-based :meth:`load_quantized_model` whenever
            possible.

        The directory must contain:
        - ``model.pt`` (serialized with ``torch.save``)
        - Tokenizer files

        .. warning::
            This method deserializes ``model.pt`` with
            ``torch.load(..., weights_only=False)``. Because PyTorch ``.pt``
            checkpoints use Python's ``pickle``, a maliciously crafted
            ``model.pt`` can execute arbitrary code during deserialization
            (CWE-502). ``weights_only=False`` is required here because the
            ``.pt`` format preserves full custom module objects (e.g.
            ``LoRAGPTQLinear``) that cannot be reconstructed from tensors
            alone. Only load ``model.pt`` files that you produced yourself
            or obtained from a fully trusted source. For untrusted or
            third-party models, prefer the safetensors-based
            :meth:`load_quantized_model`, which does not execute code.

        Args:
            save_directory: Path to the saved model directory.
            device_map: Device placement (default: ``"auto"``).
                Set to ``""`` or ``None`` to skip device placement.
            local_files_only: Passed to ``AutoTokenizer.from_pretrained``.
            allow_unsafe_deserialization: Must be explicitly set to ``True``
                to acknowledge the unsafe-deserialization risk described
                above and permit loading. Defaults to ``False``, in which
                case this method raises before any code can be executed.

        Returns:
            (model, tokenizer)

        Raises:
            ValueError: If ``allow_unsafe_deserialization`` is not ``True``.

        Example:
            >>> model, tokenizer = QuantizedModelLoader.load_quantized_model_pt(
            ...     "./quantized_model_lora",
            ...     allow_unsafe_deserialization=True,  # trusted source only
            ... )
        """
        save_directory = os.path.abspath(save_directory)
        if not os.path.isdir(save_directory):
            raise FileNotFoundError(f"Saved model directory not found: {save_directory}")

        model_path = os.path.join(save_directory, "model.pt")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"model.pt not found in {save_directory}. "
                "This directory may have been saved with save_quantized_model() "
                "(safetensors format); use load_quantized_model() instead."
            )

        if not allow_unsafe_deserialization:
            raise ValueError(
                f"Refusing to load '{model_path}': loading a .pt model uses "
                "torch.load(weights_only=False), which deserializes arbitrary "
                "Python objects via pickle and can execute code embedded in a "
                "malicious file (CWE-502). Only load model.pt files you produced "
                "yourself or obtained from a fully trusted source, then pass "
                "allow_unsafe_deserialization=True to acknowledge this risk. "
                "For untrusted or third-party models, use the safetensors-based "
                "load_quantized_model() instead."
            )

        logger.warning(
            "Loading '%s' with torch.load(weights_only=False); arbitrary code in "
            "a malicious checkpoint can execute during deserialization. Ensure "
            "this model.pt comes from a trusted source.",
            model_path,
        )
        model = torch.load(model_path, map_location="cpu", weights_only=False)

        if device_map:
            try:
                from accelerate import dispatch_model, infer_auto_device_map

                device_map_resolved = infer_auto_device_map(model)
                model = dispatch_model(model, device_map=device_map_resolved)
            except ImportError:
                model = model.to(get_default_device())

        tokenizer = AutoTokenizer.from_pretrained(
            save_directory,
            local_files_only=local_files_only,
        )

        return model, tokenizer

    @staticmethod
    def _load_generation_config(model: torch.nn.Module, save_directory: str) -> None:
        """Attach ``generation_config.json`` when present in the save directory.

        ``AutoModel*.from_config`` builds an empty model without the
        checkpoint's generation defaults.  Multimodal Gemma 4 models rely on
        fields such as ``suppress_tokens`` to block modality delimiter tokens
        during text-only ``generate()``.
        """
        gen_config_path = os.path.join(save_directory, "generation_config.json")
        if not os.path.isfile(gen_config_path):
            return
        model.generation_config = GenerationConfig.from_pretrained(save_directory)
        logger.info("Loaded generation_config.json from %s", save_directory)

    @staticmethod
    def _load_config_and_quant_config(save_directory: str) -> Tuple[Dict, Dict]:
        """Load config.json and return (config_dict, quant_config) with validation.

        The quantization_config schema is validated by the same
        :func:`onecomp.utils.quant_config.validate_quant_config` used by the
        save path, so saving and loading enforce identical required keys and
        raise the same exception type.

        Raises:
            FileNotFoundError: If config.json is missing.
            ValueError: If quantization_config, quant_method, or
                modules_in_block_to_quantize is missing.
        """
        config_path = os.path.join(save_directory, "config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"config.json not found in {save_directory}")

        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

        quant_config = config_dict.get("quantization_config")
        validate_quant_config(quant_config, "config.json")

        return config_dict, quant_config

    @staticmethod
    def _cast_fp16_to_target_dtype(model: torch.nn.Module, target_dtype: torch.dtype) -> List[str]:
        """Cast fp16 params/buffers of non-quantized modules to ``target_dtype``.

        Quantized layers (``GPTQLinear``, ``DoubleBinaryLinear``,
        ``MultipathMDBFLinear`` and its per-path ``MDBFLinear`` children,
        ``OneBitLinear``) are skipped so their fp16 metadata (e.g. GPTQ
        ``scales``, OneBit ``a``/``b`` scaling vectors, MDBF amplitude
        buffers) is preserved.  The skip applies per visited module —
        skipping a parent does not skip its children — so ``MDBFLinear``
        (where the MDBF amplitudes actually live) must be listed in
        addition to its ``MultipathMDBFLinear`` parent.
        Only fp16 tensors are cast: fp32 params (e.g. fp32 LayerNorm in
        mixed-precision models) and other dtypes are left untouched.

        Args:
            model: The model whose parameters/buffers should be normalised.
            target_dtype: Destination dtype.  When equal to
                ``torch.float16`` this is a no-op.

        Returns:
            Fully-qualified names of every parameter / buffer whose
            dtype was actually converted (e.g. ``"model.layers.0.mlp.
            down_proj.weight"``).  An empty list means nothing needed
            casting (or ``target_dtype == torch.float16``).  The list
            form makes it easy for tests and operators to inspect
            which submodules were touched by the safety net.
        """
        converted: List[str] = []
        if target_dtype == torch.float16:
            return converted
        skip_types = (
            GPTQLinear,
            DoubleBinaryLinear,
            MDBFLinear,
            MultipathMDBFLinear,
            OneBitLinear,
        )
        for mod_name, mod in model.named_modules():
            if isinstance(mod, skip_types):
                continue
            for p_name, p in mod.named_parameters(recurse=False):
                if p.dtype == torch.float16:
                    p.data = p.data.to(target_dtype)
                    full_name = f"{mod_name}.{p_name}" if mod_name else p_name
                    converted.append(full_name)
            for b_name, b in mod.named_buffers(recurse=False):
                if b.dtype == torch.float16:
                    b.data = b.data.to(target_dtype)
                    full_name = f"{mod_name}.{b_name}" if mod_name else b_name
                    converted.append(full_name)
        return converted

    @classmethod
    def _should_retie_word_embeddings(cls, config: Any) -> bool:
        """Return True if any nesting level of ``config`` requests weight tying.

        Single-config language models (e.g. Llama, Qwen) expose
        ``tie_word_embeddings`` directly on ``model.config``.  Multi-
        config VLMs vary: ``gemma-4`` puts the flag at the top level
        but ``llama3.2-vlm-torchtune`` and other torchtune-derived
        checkpoints place it inside ``text_config`` only, so the naive
        ``getattr(model.config, "tie_word_embeddings", False)`` would
        miss the tying request and skip the re-tie that
        ``load_state_dict(..., assign=True)`` necessitates.

        We walk the config tree shallowly: any direct sub-attribute
        that itself exposes ``tie_word_embeddings`` is inspected.  The
        check is intentionally non-recursive past one level because
        HuggingFace nests language sub-configs at most one level deep
        in practice (``text_config``, ``language_config`` etc.) and a
        deeper recursion would risk being confused by unrelated
        sub-objects.

        Args:
            config: A ``transformers.PretrainedConfig``-like object
                (anything supporting ``getattr``).

        Returns:
            ``True`` if ``tie_word_embeddings`` is truthy at the top
            level or on any direct sub-attribute that itself looks
            like a config (i.e. carries a ``tie_word_embeddings``
            attribute).  ``False`` otherwise.
        """
        if getattr(config, "tie_word_embeddings", False):
            return True
        try:
            sub_items = vars(config).items()
        except TypeError:
            return False
        for _, value in sub_items:
            # Duck-type check: only descend into things that themselves
            # carry the flag, so we don't accidentally walk unrelated
            # auxiliary objects (e.g. tokenizer caches) that happen to
            # be stored on the config.
            if hasattr(value, "tie_word_embeddings") and getattr(
                value, "tie_word_embeddings", False
            ):
                return True
        return False

    @classmethod
    def _retie_lm_head_if_needed(cls, model: torch.nn.Module, incompat) -> None:
        """Validate the just-loaded state_dict and re-tie lm_head if needed.

        ``load_state_dict(..., assign=True)`` swaps Parameter objects in
        place, which breaks the weight sharing established by
        ``from_config`` for models with ``tie_word_embeddings=True``.
        Concretely, ``embed_tokens.weight`` gets replaced by the bf16
        tensor from the checkpoint while ``lm_head.weight`` keeps its
        original (often fp16) tensor, leading to a dtype mismatch at the
        final ``F.linear`` call during generation. Re-tie when (a) the
        config tree still asks for it (multi-config VLMs such as Llama
        3.2-Vision place the flag in ``text_config`` rather than at the
        top level, so we walk the nested configs) and (b) ``lm_head`` is
        still a plain ``nn.Linear`` -- if it has been replaced by a
        quantized layer (e.g. ``GPTQLinear``) it has no ``weight``
        attribute to retie and tying would be meaningless.

        ``lm_head.weight`` is also legitimately absent from the checkpoint
        for tied-embedding models (HF's own save_pretrained does not
        duplicate a tensor that shares storage with
        ``embed_tokens.weight``), so it must not be flagged as a critical
        missing key by :meth:`_check_load_state_dict_result` when we are
        about to re-tie it here.
        """
        should_retie = cls._should_retie_lm_head(model)
        cls._check_load_state_dict_result(
            incompat,
            expected_missing={"lm_head.weight"} if should_retie else frozenset(),
        )
        if should_retie:
            model.tie_weights()
            logger.info("Re-tied lm_head to embed_tokens after assign-load")

    @classmethod
    def _should_retie_lm_head(cls, model: torch.nn.Module) -> bool:
        """Return True if the config asks to tie ``lm_head`` and it is a plain ``nn.Linear``."""
        return cls._should_retie_word_embeddings(model.config) and isinstance(
            getattr(model, "lm_head", None), torch.nn.Linear
        )

    @staticmethod
    def _resolve_dtype_from_config(
        config_dict: Dict,
    ) -> Optional[torch.dtype]:
        """Read ``torch_dtype`` / ``dtype`` from a config dict.

        Accepts both the JSON-serialised string form (e.g. ``"bfloat16"``)
        and a real ``torch.dtype`` value.  Returns ``None`` when the field
        is missing, ``"auto"``, or otherwise unresolvable.
        """
        for key in ("torch_dtype", "dtype"):
            val = config_dict.get(key)
            if isinstance(val, torch.dtype):
                return val
            if isinstance(val, str) and val and val != "auto":
                resolved = getattr(torch, val, None)
                if isinstance(resolved, torch.dtype):
                    return resolved
        return None

    @classmethod
    def _build_empty_model_from_config(
        cls,
        config_dict: Dict,
        torch_dtype: Optional[torch.dtype] = None,
        *,
        save_directory: Optional[str] = None,
        trust_remote_code: bool = False,
        local_files_only: bool = True,
    ) -> torch.nn.Module:
        """Build an empty CausalLM model from config_dict.

        Raises:
            ValueError: If model_type cannot be resolved or custom code is not trusted.
        """
        clean_config = dict(config_dict)
        clean_config.pop("quantization_config", None)

        model_type = clean_config.get("model_type")

        # Default to the dtype recorded in config.json so the empty model
        # starts in the same dtype as the saved checkpoint.  This avoids
        # leaving non-quantized submodules at the hard-coded fp16 default
        # if ``load_state_dict(..., assign=True)`` cannot find their key
        # in the state_dict (e.g. tied or path-shifted VLM submodules).
        if torch_dtype is None:
            torch_dtype = cls._resolve_dtype_from_config(clean_config)
        dtype = torch_dtype if torch_dtype is not None else torch.float16
        if not model_type or model_type not in CONFIG_MAPPING:
            auto_map = clean_config.get("auto_map") or {}
            if not (
                save_directory
                and auto_map.get("AutoConfig")
                and auto_map.get("AutoModelForCausalLM")
            ):
                raise ValueError(
                    f"Cannot build config: model_type={model_type!r} not in CONFIG_MAPPING."
                )
            if not trust_remote_code:
                raise ValueError(
                    f"Loading model_type={model_type!r} requires trust_remote_code=True."
                )
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            # Resolve custom classes without passing Hub kwargs to the model.
            config_cls = get_class_from_dynamic_module(
                auto_map["AutoConfig"], save_directory, local_files_only=local_files_only
            )
            model_cls = get_class_from_dynamic_module(
                auto_map["AutoModelForCausalLM"],
                save_directory,
                local_files_only=local_files_only,
            )
            model_config = config_cls.from_dict(clean_config)
            model_config._name_or_path = save_directory
            return model_cls._from_config(model_config, dtype=dtype)

        config_cls = CONFIG_MAPPING[model_type]
        model_config = config_cls.from_dict(clean_config)
        try:
            return AutoModelForCausalLM.from_config(model_config, dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_config(model_config, dtype=dtype)

    @staticmethod
    def _set_module_by_name(
        model: torch.nn.Module, full_name: str, module: torch.nn.Module
    ) -> None:
        """Replace the submodule at *full_name* (dotted path) with *module*."""
        name_to_module = dict(model.named_modules())
        parent_name, _, child_name = full_name.rpartition(".")
        parent = name_to_module.get(parent_name, model)
        setattr(parent, child_name, module)

    @classmethod
    def _remap_state_dict_keys(cls, state_dict: dict, model: torch.nn.Module) -> dict:
        """Rewrite checkpoint keys so they match model parameter paths.

        Quantized models are saved from a from_pretrained instance whose
        submodule naming can differ from the from_config model built at
        load time.  Without remapping, load_state_dict(..., assign=True)
        silently skips mismatched keys and leaves layers at their empty-model
        initial values (often all zeros for quantized buffers).

        Quantized layers are resolved by _replace_quantized_layers before
        this method runs. Therefore this method only remaps ordinary model
        parameters and buffers; quantizer-specific tensor fields are already
        materialized under their actual module prefixes.

        Args:
            state_dict: Tensors loaded from *.safetensors.
            model: Empty model returned by _build_empty_model_from_config.

        Returns:
            A new dict with keys renamed where a unique target exists in
            model.  Unmatched keys are kept under their original names
            so strict=False loading can still proceed.
        """
        model_keys = set(dict(model.named_parameters())) | set(dict(model.named_buffers()))
        if not any(
            cls._apply_known_state_dict_key_rewrites(key) is not None for key in state_dict
        ) and all(key in model_keys for key in state_dict):
            return state_dict

        remapped: dict = {}
        rewrite_count = 0
        for ckpt_key, tensor in state_dict.items():
            if ckpt_key in model_keys:
                remapped[ckpt_key] = tensor
                continue

            target_key = cls._resolve_state_dict_key(ckpt_key, model_keys)
            if target_key is not None and target_key != ckpt_key:
                remapped[target_key] = tensor
                rewrite_count += 1
            else:
                remapped[ckpt_key] = tensor

        if rewrite_count:
            logger.info(
                "Remapped %d state_dict key(s) to match model module paths",
                rewrite_count,
            )
        return remapped

    @staticmethod
    def _known_state_dict_key_rewrite_candidates(ckpt_key: str) -> List[str]:
        """Return candidate keys for known save/load prefix drift."""
        candidates: List[str] = []

        # Gemma-like:
        # model.language_model.model.layers.* -> model.language_model.layers.*
        if ".language_model.model." in ckpt_key:
            candidates.append(ckpt_key.replace(".language_model.model.", ".language_model.", 1))

        # Composite wrapper -> text-only:
        # model.language_model.layers.* -> model.layers.*
        if ckpt_key.startswith("model.language_model."):
            candidates.append("model." + ckpt_key[len("model.language_model.") :])

        if ckpt_key.startswith("language_model.model."):
            candidates.append("model." + ckpt_key[len("language_model.model.") :])

        if ckpt_key.startswith("language_model."):
            candidates.append("model." + ckpt_key[len("language_model.") :])

        return list(dict.fromkeys(candidates))

    @staticmethod
    def _apply_known_state_dict_key_rewrites(ckpt_key: str) -> Optional[str]:
        """Return a rewritten key for known save/load prefix drift, else None."""
        candidates = QuantizedModelLoader._known_state_dict_key_rewrite_candidates(ckpt_key)
        return candidates[0] if candidates else None

    @staticmethod
    def _resolve_state_dict_key(ckpt_key: str, model_keys: set) -> Optional[str]:
        """Return the remapped key for ckpt_key, or None if unknown.

        Important:
            Only return a candidate if it exists in model_keys. Quantized
            buffers do not exist before _replace_quantized_layers(), so they
            are handled in _replace_quantized_layers() instead.
        """
        for candidate in QuantizedModelLoader._known_state_dict_key_rewrite_candidates(ckpt_key):
            if candidate in model_keys:
                return candidate

        # Generic unique suffix fallback for non-quantized params/buffers.
        # Try every trailing sub-path, longest (most specific) first, so a
        # deeper match is preferred over a shorter one that happens to be
        # unique only by coincidence.
        parts = ckpt_key.split(".")
        for start in range(len(parts)):
            suffix = ".".join(parts[start:])
            hits = [name for name in model_keys if name.endswith(suffix)]
            if len(hits) == 1:
                return hits[0]

        return None

    @staticmethod
    def _load_state_dict_from_dir(directory: str) -> dict:
        """Load all tensors from *.safetensors in *directory*.

        Raises:
            FileNotFoundError: If no *.safetensors files are found in *directory*.
        """
        state_dict: dict = {}
        safetensors_files = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
        if safetensors_files:
            for f in safetensors_files:
                state_dict.update(load_file(f))
        if not state_dict:
            raise FileNotFoundError(
                f"No model weights found in {directory}. " "Expected *.safetensors files."
            )
        return state_dict

    @staticmethod
    def _flatten_module_names(module_list) -> List[str]:
        """Flatten modules_in_block_to_quantize.

        Supports both:
          ["model.layers.0.mlp.up_proj", ...]
        and nested forms:
          [["...q_proj", "...k_proj"], ["...up_proj"]]
        """
        names: List[str] = []

        def rec(x):
            if isinstance(x, str):
                names.append(x)
            elif isinstance(x, (list, tuple)):
                for y in x:
                    rec(y)

        rec(module_list)
        return names

    @staticmethod
    def _resolve_module_name(
        name: str,
        name_to_module: Dict[str, torch.nn.Module],
    ) -> Optional[str]:
        """Resolve a quantized module name to the actual model module path."""
        if name in name_to_module:
            return name

        match = re.search(r"(layers\.\d+\..+)$", name)
        if not match:
            return None

        suffix = match.group(1)
        hits = [n for n in name_to_module if n.endswith(suffix)]

        if len(hits) == 1:
            return hits[0]

        if len(hits) > 1:
            lang_hits = [h for h in hits if "language_model" in h]
            if len(lang_hits) == 1:
                return lang_hits[0]
            raise RuntimeError(f"Ambiguous module suffix match for {name}: {hits[:20]}")

        return None

    @staticmethod
    def _build_state_dict_prefix_map(state_dict: dict) -> Dict[str, List[str]]:
        """Build prefix -> full keys map.

        Every ancestor prefix of a key is registered, not just its immediate
        parent.  Quantizers whose per-layer tensors live in nested submodules
        must still be discoverable under the *layer* prefix: MDBF stores one
        ``paths.{p}`` submodule per pass, so its tensors sit two levels below
        the quantized ``nn.Linear`` that gets replaced.

        Example:
          model.layers.0.mlp.up_proj.qweight            (GPTQ)
          -> model.layers.0.mlp.up_proj, model.layers.0.mlp, ...
          model.layers.0.mlp.down_proj.paths.0.A_amp    (MDBF)
          -> model.layers.0.mlp.down_proj.paths.0,
             model.layers.0.mlp.down_proj, model.layers.0.mlp, ...
        """
        prefix_map: Dict[str, List[str]] = {}

        for key in state_dict:
            prefix, sep, _field = key.rpartition(".")
            while sep:
                prefix_map.setdefault(prefix, []).append(key)
                prefix, sep, _ = prefix.rpartition(".")

        return prefix_map

    @staticmethod
    def _find_layer_state(
        target_name: str,
        state_dict: dict,
        sd_prefix_map: Dict[str, List[str]],
    ) -> Tuple[dict, Optional[str]]:
        """Find tensors belonging to a quantized layer.

        Returns:
            (layer_sd, source_prefix)

        layer_sd is field-name based, relative to the layer prefix:
            {"qweight": tensor, "scales": tensor, ...}
            {"scaling0": tensor, "bp": tensor, ...}
            {"paths.0.A_amp": tensor, ..., "bias": tensor}

        This is intentionally quantizer-agnostic: nested fields keep their
        dotted remainder so quantizers with per-path submodules (MDBF) get
        the same key layout their ``from_saved_state`` expects.
        """
        exact_keys = sd_prefix_map.get(target_name)
        if exact_keys:
            return (
                {k[len(target_name) + 1 :]: state_dict[k] for k in exact_keys},
                target_name,
            )

        match = re.search(r"(layers\.\d+\..+)$", target_name)
        if not match:
            return {}, None

        suffix = match.group(1)
        hits = [prefix for prefix in sd_prefix_map if prefix.endswith(suffix)]

        if len(hits) == 1:
            source_prefix = hits[0]
            return (
                {k[len(source_prefix) + 1 :]: state_dict[k] for k in sd_prefix_map[source_prefix]},
                source_prefix,
            )

        if len(hits) > 1:
            lang_hits = [h for h in hits if "language_model" in h]
            if len(lang_hits) == 1:
                source_prefix = lang_hits[0]
                return (
                    {
                        k[len(source_prefix) + 1 :]: state_dict[k]
                        for k in sd_prefix_map[source_prefix]
                    },
                    source_prefix,
                )

            raise RuntimeError(
                f"Ambiguous state_dict prefix for {target_name}, " f"suffix={suffix}: {hits[:20]}"
            )

        return {}, None

    @staticmethod
    def _materialize_layer_state_dict(
        state_dict: dict,
        *,
        source_prefix: str,
        target_prefix: str,
        layer_sd: dict,
    ) -> dict:
        """Move one layer's tensors from source_prefix to target_prefix.

        This is the key generic fix.

        GPTQ:
          source.qweight -> target.qweight
          source.scales  -> target.scales

        DBF:
          source.scaling0 -> target.scaling0
          source.bp       -> target.bp

        Future quantizers:
          source.<any_field> -> target.<same_field>
        """
        if not layer_sd:
            raise RuntimeError(f"No layer state found for {target_prefix}")

        if source_prefix == target_prefix:
            return state_dict

        for field, tensor in layer_sd.items():
            source_key = f"{source_prefix}.{field}"
            target_key = f"{target_prefix}.{field}"

            if target_key in state_dict and target_key != source_key:
                raise RuntimeError(
                    "State dict key collision while remapping quantized layer: "
                    f"{source_key} -> {target_key}"
                )

            state_dict[target_key] = tensor

            if source_key in state_dict and source_key != target_key:
                del state_dict[source_key]

        return state_dict

    @staticmethod
    def _resolve_name_by_layer_suffix(
        name: str,
        candidates: Dict[str, Any],
        *,
        on_ambiguous: str = "first",
    ) -> Optional[str]:
        """Resolve *name* against *candidates* by exact or layer-suffix match.

        ``on_ambiguous`` controls what happens when the suffix matches more than
        one candidate:

        - ``"first"`` (default): keep the quantized-layer load path best-effort
          by preferring a single ``language_model`` hit, then falling back to
          ``hits[0]``. This is intended for VLM tied/shared submodules that
          point at the *same* weights.
        - ``"error"``: raise ``ValueError``. Required for the LoRA re-wrap path,
          where colliding candidates can be *distinct* layers (e.g. the same
          ``layers.N.<suffix>`` under both ``language_model`` and ``vision``),
          so ambiguity is rejected before applying the ``language_model``
          preference.
        """
        if name in candidates:
            return name

        # For VLMs with tied/shared submodules, only the prefix may differ.
        match = re.search(r"(layers\.\d+\..+)$", name)
        if not match:
            return None
        suffix = match.group(1)
        hits = [candidate for candidate in candidates if candidate.endswith(suffix)]
        if len(hits) > 1:
            if on_ambiguous == "error":
                logger.warning(
                    "Ambiguous suffix %s for %s: %s",
                    suffix,
                    name,
                    hits,
                )
                raise ValueError(
                    f"Ambiguous layer-suffix match for {name!r}: suffix {suffix!r} "
                    f"matches multiple candidates {hits}. Refusing to guess which "
                    "layer to target."
                )
            lang_hits = [candidate for candidate in hits if "language_model" in candidate]
            if len(lang_hits) == 1:
                hits = lang_hits
            else:
                logger.warning(
                    "Ambiguous suffix %s for %s: %s",
                    suffix,
                    name,
                    hits,
                )
        return hits[0] if hits else None

    @staticmethod
    def _replace_quantized_layers(model, state_dict: dict, quant_config: dict) -> dict:
        """Replace ``nn.Linear`` with empty quantized modules.

        In addition, materialize quantized tensor keys from checkpoint source
        prefixes to actual model module prefixes. This avoids GPTQ/DBF/MDBF/
        OneBit buffers staying all-zero when config and checkpoint prefixes
        differ.
        """
        quant_method = quant_config["quant_method"]
        # mixed_* use the same tensor format as the base method (e.g. mixed_gptq -> gptq)
        if quant_method and quant_method.startswith("mixed_"):
            effective_method = quant_method[len("mixed_") :]
        else:
            effective_method = quant_method

        # Validate that all entries in quantization_bits use the same quant method.
        # Per-layer method switching is not supported; raise early with a clear message.
        quantization_bits_list = quant_config.get("quantization_bits")
        if quantization_bits_list:
            methods_found: set = set()
            for layer_cfg in quantization_bits_list:
                for mod_cfg in layer_cfg.values():
                    if isinstance(mod_cfg, dict) and "method" in mod_cfg:
                        methods_found.add(mod_cfg["method"])
            if len(methods_found) > 1:  # TODO: support mixed methods
                raise ValueError(
                    "Mixed quantization methods across layers are not supported. "
                    f"Found methods: {sorted(methods_found)}. "
                    "All layers must use the same quantization method."
                )

        if "modules_in_block_to_quantize" not in quant_config:
            raise ValueError(
                "modules_in_block_to_quantize is required in quantization_config "
                "but was not found."
            )
        module_list = quant_config["modules_in_block_to_quantize"]
        if not module_list:
            return state_dict

        flat_module_list = QuantizedModelLoader._flatten_module_names(module_list)
        quantization_bits_list = quant_config.get("quantization_bits") or []
        if quant_method and quant_method.startswith("mixed_") and quantization_bits_list:
            # Build from quantization_bits; use the first module name to infer
            # the layer prefix, while still supporting nested module_list forms.
            first_name = flat_module_list[0] if flat_module_list else "model.layers.0"
            prefix_match = re.match(r"^(.+\.layers)\.\d+\.", first_name)
            prefix = prefix_match.group(1) if prefix_match else "model.layers"
            quantized_names = sorted(
                f"{prefix}.{i}.{suffix}"
                for i, layer_cfg in enumerate(quantization_bits_list)
                if isinstance(layer_cfg, dict)
                for suffix in layer_cfg
            )
        else:
            quantized_names = sorted(flat_module_list)

        name_to_module = dict(model.named_modules())
        sd_prefix_map = QuantizedModelLoader._build_state_dict_prefix_map(state_dict)

        replaced = 0
        missing_modules = []
        missing_states = []

        for saved_name in quantized_names:
            target_name = QuantizedModelLoader._resolve_module_name(
                saved_name,
                name_to_module,
            )

            if target_name is None:
                missing_modules.append(saved_name)
                continue

            layer_sd, source_prefix = QuantizedModelLoader._find_layer_state(
                target_name,
                state_dict,
                sd_prefix_map,
            )

            if not layer_sd:
                layer_sd, source_prefix = QuantizedModelLoader._find_layer_state(
                    saved_name,
                    state_dict,
                    sd_prefix_map,
                )

            if not layer_sd or source_prefix is None:
                missing_states.append((saved_name, target_name))
                continue

            state_dict = QuantizedModelLoader._materialize_layer_state_dict(
                state_dict,
                source_prefix=source_prefix,
                target_prefix=target_name,
                layer_sd=layer_sd,
            )

            linear = name_to_module[target_name]
            in_features, out_features = linear.in_features, linear.out_features

            if effective_method == "gptq":
                layer_wbits = resolve_gptq_layer_wbits(saved_name, quant_config)
                layer_groupsize = resolve_gptq_layer_group_size(saved_name, quant_config)
                quantized_module = GPTQLinear.from_saved_state(
                    layer_sd,
                    in_features=in_features,
                    out_features=out_features,
                    wbits=layer_wbits,
                    groupsize=layer_groupsize,
                    actorder=get_quant_param(
                        quant_config,
                        "desc_act",
                        "actorder",
                        default=False,
                    ),
                    empty=True,
                    checkpoint_format=get_quant_param(
                        quant_config,
                        "checkpoint_format",
                        default="gptq",
                    ),
                )
            elif effective_method == "dbf":
                layer_target_bits = resolve_dbf_layer_bits(saved_name, quant_config)
                quantized_module = DoubleBinaryLinear.from_saved_state(
                    layer_sd,
                    in_features=in_features,
                    out_features=out_features,
                    empty=True,
                    target_bits=layer_target_bits,
                )
            elif effective_method == "mdbf":
                layer_target_bits = resolve_mdbf_layer_bits(saved_name, quant_config)
                MultipathMDBFLinear.validate_saved_state(
                    layer_sd,
                    layer_name=saved_name,
                    expected_paths=resolve_mdbf_paths(quant_config),
                    expects_bias=getattr(linear, "bias", None) is not None,
                )
                quantized_module = MultipathMDBFLinear.from_saved_state(
                    layer_sd,
                    in_features=in_features,
                    out_features=out_features,
                    empty=True,
                    target_bits=layer_target_bits,
                )
            elif effective_method == "onebit":
                quantized_module = OneBitLinear.from_saved_state(
                    layer_sd,
                    in_features=in_features,
                    out_features=out_features,
                    empty=True,
                )
            else:
                raise ValueError(
                    f"Unknown quant_method: {quant_method} (effective: {effective_method})"
                )

            QuantizedModelLoader._set_module_by_name(model, target_name, quantized_module)
            replaced += 1

        if missing_modules or missing_states:
            raise RuntimeError(
                "Failed to replace/load all quantized layers.\n"
                f"expected={len(quantized_names)}, replaced={replaced}\n"
                f"missing_modules={missing_modules[:50]}\n"
                f"missing_states={missing_states[:50]}"
            )

        logger.info(
            "Replaced %d %s quantized layer(s)",
            replaced,
            effective_method,
        )

        return state_dict

    @staticmethod
    def _check_load_state_dict_result(incompat, expected_missing=frozenset()) -> None:
        """Raise if critical keys were not loaded.

        Args:
            expected_missing: Keys allowed to be missing without raising,
                e.g. ``lm_head.weight`` for a tied-embedding model where the
                checkpoint legitimately omits it and the caller re-ties it
                after this check.
        """
        missing = [k for k in getattr(incompat, "missing_keys", []) if k not in expected_missing]
        unexpected = list(getattr(incompat, "unexpected_keys", []))
        QuantizedModelLoader._raise_on_critical_keys(missing, unexpected)

        if missing:
            logger.warning("Non-critical missing keys: %d", len(missing))
            for k in missing[:20]:
                logger.warning("  missing: %s", k)

        if unexpected:
            logger.warning("Non-critical unexpected keys: %d", len(unexpected))
            for k in unexpected[:20]:
                logger.warning("  unexpected: %s", k)

    @staticmethod
    def _raise_on_critical_keys(missing: list[str], unexpected: list[str]) -> None:
        """Raise if a key left out of ``load_state_dict`` names a weight-carrying tensor.

        Args:
            missing: Model keys the state_dict did not provide.
            unexpected: State_dict keys the model did not accept.

        Raises:
            RuntimeError: If any of the keys is critical.
        """
        # Weight-carrying tensor names of every quantizer: missing one means
        # the layer silently kept its empty-model zeros.
        critical_patterns = (
            "embed_tokens",
            "lm_head",
            ".qweight",
            ".qzeros",
            ".scales",
            ".g_idx",
            ".scaling0",
            ".bp",
            ".A_sign_packed",
            ".B_sign_packed",
            ".A_amp",
            ".B_amp",
            ".Q_U_amp",
            ".Q_V_amp",
        )

        critical_missing = [
            k
            for k in missing
            if (k.endswith("norm.weight") or any(p in k for p in critical_patterns))
        ]

        critical_unexpected = [
            k
            for k in unexpected
            if (k.endswith("norm.weight") or any(p in k for p in critical_patterns))
        ]

        if critical_missing or critical_unexpected:
            raise RuntimeError(
                "Critical state_dict mismatch after quantized model loading.\n"
                f"critical_missing={len(critical_missing)}\n"
                + "\n".join(f"  MISSING: {k}" for k in critical_missing[:80])
                + "\n"
                f"critical_unexpected={len(critical_unexpected)}\n"
                + "\n".join(f"  UNEXPECTED: {k}" for k in critical_unexpected[:80])
            )

    @staticmethod
    def _assert_quantized_modules_loaded(model: torch.nn.Module) -> None:
        """Detect all-zero or invalid quantized buffers after loading."""
        bad = []

        for name, module in model.named_modules():
            cls_name = module.__class__.__name__

            if cls_name == "GPTQLinear":
                required_attrs = ["qweight", "qzeros", "scales", "g_idx"]
                nonzero_attrs = {"qweight", "scales"}
            elif cls_name == "DoubleBinaryLinear":
                # Real attribute names (see DoubleBinaryLinear.__init__ /
                # from_saved_state): scaling0/scaling2/scaling4 are the
                # 3 stage scale vectors, bp1/bp3 are the packed binary
                # weight matrices. There is no plain "scaling"/"bp" attr.
                required_attrs = ["scaling0", "scaling2", "scaling4", "bp1", "bp3"]
                nonzero_attrs = {"bp1", "bp3"}
            elif cls_name == "MDBFLinear":
                # MDBF buffers live on the per-path MDBFLinear children of
                # MultipathMDBFLinear, not on the wrapper, so the check keys on
                # the path class (which also covers a bare single-path layer).
                # The amplitudes are the nonzero probe: an all-(-1) sign matrix
                # would pack to all-zero bits, so the packed signs alone cannot
                # distinguish "not loaded" from a valid degenerate sign matrix.
                # Requiring the packed buffers assumes GemLite is off, which
                # holds right after from_saved_state().
                required_attrs = [
                    "A_sign_packed",
                    "B_sign_packed",
                    "_A_sign_shape",
                    "_B_sign_shape",
                    "A_amp",
                    "B_amp",
                    "Q_U_amp",
                    "Q_V_amp",
                ]
                nonzero_attrs = {"A_amp", "B_amp", "Q_U_amp", "Q_V_amp"}
            else:
                continue

            for attr in required_attrs:
                if not hasattr(module, attr):
                    bad.append((name, attr, "missing"))
                    continue

                tensor = getattr(module, attr)

                if not isinstance(tensor, torch.Tensor):
                    bad.append((name, attr, "not_tensor"))
                    continue

                if tensor.numel() == 0:
                    bad.append((name, attr, "empty"))
                    continue

                if not torch.isfinite(tensor.detach().float()).all().item():
                    bad.append((name, attr, "non_finite"))
                    continue

                if attr in nonzero_attrs and torch.count_nonzero(tensor.detach()).item() == 0:
                    bad.append((name, attr, "all_zero"))

        if bad:
            raise RuntimeError(
                f"Invalid quantized module buffers detected: {len(bad)}\n"
                + "\n".join(f"  {x}" for x in bad[:80])
            )

    @staticmethod
    def _apply_lora_adapters_from_sidecar(model, save_directory: str) -> int:
        """Re-wrap GPTQLinear layers with LoRAGPTQLinear from a PEFT-format sidecar.

        Looks for ``adapter_model.safetensors`` + ``adapter_config.json`` under
        ``save_directory/lora_adapter/``. If both are present, each referenced
        GPTQLinear layer is replaced in-place with a ``LoRAGPTQLinear`` wrapper
        populated with the saved LoRA weights.

        For backward compatibility, also checks the legacy top-level layout
        (``save_directory/adapter_model.safetensors``) used by an earlier
        version of :meth:`Runner.save_quantized_model`.

        Returns:
            int: Number of layers wrapped (0 if no adapter sidecar was found).
        """
        adapter_dir = os.path.join(save_directory, LORA_ADAPTER_SUBDIR)
        adapter_weights_path = os.path.join(adapter_dir, "adapter_model.safetensors")
        adapter_config_path = os.path.join(adapter_dir, "adapter_config.json")
        if not (os.path.isfile(adapter_weights_path) and os.path.isfile(adapter_config_path)):
            # Fallback to legacy top-level layout.
            legacy_weights = os.path.join(save_directory, "adapter_model.safetensors")
            legacy_config = os.path.join(save_directory, "adapter_config.json")
            if os.path.isfile(legacy_weights) and os.path.isfile(legacy_config):
                adapter_weights_path = legacy_weights
                adapter_config_path = legacy_config
            else:
                return 0

        with open(adapter_config_path, "r", encoding="utf-8") as f:
            adapter_config = json.load(f)

        lora_r = int(adapter_config["r"])
        lora_alpha = int(adapter_config["lora_alpha"])
        lora_dropout = float(adapter_config.get("lora_dropout", 0.0))

        adapter_sd = load_file(adapter_weights_path)

        peft_prefix = "base_model.model."
        per_layer: Dict[str, Dict[str, torch.Tensor]] = {}

        for key, tensor in adapter_sd.items():
            if not key.startswith(peft_prefix):
                logger.warning("Skipping unexpected adapter key %s", key)
                continue
            body = key[len(peft_prefix) :]
            # Support both the plain form "<path>.lora_A.weight" and PEFT's
            # adapter-name form "<path>.lora_A.default.weight".
            if body.endswith(".lora_A.weight"):
                layer_path = body[: -len(".lora_A.weight")]
                per_layer.setdefault(layer_path, {})["A"] = tensor
            elif body.endswith(".lora_B.weight"):
                layer_path = body[: -len(".lora_B.weight")]
                per_layer.setdefault(layer_path, {})["B"] = tensor
            elif body.endswith(".lora_A.default.weight"):
                layer_path = body[: -len(".lora_A.default.weight")]
                per_layer.setdefault(layer_path, {})["A"] = tensor
            elif body.endswith(".lora_B.default.weight"):
                layer_path = body[: -len(".lora_B.default.weight")]
                per_layer.setdefault(layer_path, {})["B"] = tensor
            else:
                logger.warning("Skipping unrecognized adapter key %s", key)

        if not per_layer:
            return 0

        # Inline import to avoid pulling post_process into module-import time
        # and to sidestep any circular-import risk.
        from .post_process.post_process_lora_sft import LoRAGPTQLinear

        name_to_module = dict(model.named_modules())
        wrapped = 0
        for layer_path, ab in per_layer.items():
            if "A" not in ab or "B" not in ab:
                logger.warning(
                    "Adapter layer %s missing lora_A or lora_B; skipping",
                    layer_path,
                )
                continue
            # Fail fast on ambiguity: unlike the quantized-layer path, colliding
            # candidates here can be distinct layers, so mis-wrapping would pass
            # the wrapped-count check below undetected.
            resolved_layer_path = QuantizedModelLoader._resolve_name_by_layer_suffix(
                layer_path,
                name_to_module,
                on_ambiguous="error",
            )
            if resolved_layer_path is None:
                logger.warning(
                    "Adapter references layer %s not found in model; skipping",
                    layer_path,
                )
                continue
            if resolved_layer_path != layer_path:
                logger.info(
                    "Resolved adapter layer %s -> %s by suffix match",
                    layer_path,
                    resolved_layer_path,
                )
            base_layer = name_to_module[resolved_layer_path]
            if not isinstance(base_layer, GPTQLinear):
                logger.warning(
                    "Adapter layer %s is %s, expected GPTQLinear; skipping",
                    resolved_layer_path,
                    type(base_layer).__name__,
                )
                continue

            wrapper = LoRAGPTQLinear(
                base_layer=base_layer,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            with torch.no_grad():
                wrapper.lora_A.weight.copy_(ab["A"].to(wrapper.lora_A.weight.dtype))
                wrapper.lora_B.weight.copy_(ab["B"].to(wrapper.lora_B.weight.dtype))
            # Match the base layer's device so the wrapper and base share placement.
            base_device = base_layer.qweight.device
            wrapper.to(base_device)
            QuantizedModelLoader._set_module_by_name(model, resolved_layer_path, wrapper)
            wrapped += 1

        if wrapped < len(per_layer):
            expected = len(per_layer)
            skipped = expected - wrapped
            raise ValueError(
                "Failed to apply LoRA adapter sidecar fully: "
                f"applied {wrapped}/{expected} layer(s), skipped {skipped}. "
                "See preceding WARNING logs for skipped layer names and reasons."
            )

        logger.info(
            "Re-wrapped %d GPTQLinear layers with LoRAGPTQLinear from adapter sidecar",
            wrapped,
        )
        return wrapped
