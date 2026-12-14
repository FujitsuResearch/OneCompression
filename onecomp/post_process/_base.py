"""
Base class for post-quantization processes.

Copyright 2025-2026 Fujitsu Ltd.

Author: Keiji Kimura

"""

import copy
import json
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from typing import Optional

import torch.nn as nn

from ..model_config import ModelConfig
from ..utils.quant_config import validate_quantized_model_config
from ._runtime import (
    append_post_process_metadata,
    prepare_quantized_model_for_post_process,
)


def _serialize_metadata_value(value):
    """Recursively serialize dataclasses while excluding non-persistent fields."""
    if is_dataclass(value):
        return {
            data_field.name: _serialize_metadata_value(getattr(value, data_field.name))
            for data_field in fields(value)
            if data_field.metadata.get("persist", True) is not False
        }
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_serialize_metadata_value(item) for item in value))
    if isinstance(value, list):
        return type(value)(_serialize_metadata_value(item) for item in value)
    if isinstance(value, tuple):
        return type(value)(_serialize_metadata_value(item) for item in value)
    if isinstance(value, dict):
        return type(value)(
            (
                _serialize_metadata_value(key),
                _serialize_metadata_value(item),
            )
            for key, item in value.items()
        )
    return copy.deepcopy(value)


@dataclass
class PostQuantizationProcess(metaclass=ABCMeta):
    """Abstract base class for post-quantization processes

    Post-quantization processes are executed after the main quantization
    step (e.g., GPTQ, DBF).  Each process receives a quantized model
    on CPU (with quantized inference layers such as ``GPTQLinear``)
    and may modify it in-place.

    Subclasses must implement ``_run()`` method.
    ``name`` is automatically set to the class name if not provided.

    Args:
        name (str or None):
            Human-readable name used in log messages.
            If None, automatically set to the class name.

    Examples:
        Typical usage via ``Runner``:

        >>> from onecomp import Runner, ModelConfig, GPTQ, BlockWisePTQ
        >>> model_config = ModelConfig(model_id="meta-llama/Llama-2-7b-hf")
        >>> quantizer = GPTQ(wbits=4, groupsize=128)
        >>> runner = Runner(
        ...     model_config=model_config,
        ...     quantizer=quantizer,
        ...     post_processes=[BlockWisePTQ()],
        ... )
        >>> runner.run()

    """

    name: Optional[str] = None

    def __post_init__(self):
        if self.name is None:
            self.name = type(self).__name__

    def run(
        self,
        quantized_model: nn.Module,
        model_config: ModelConfig,
    ) -> None:
        """Execute the post-quantization process.

        The model is moved to CPU and validated before the subclass
        implementation runs. Implementations may move it to
        GPU for computation, but **must move it back to CPU before
        returning** so that subsequent processes and ``Runner`` methods
        (e.g. evaluation, saving) can work without device assumptions.
        Successful runs append audit metadata to
        ``model.config.quantization_config["onecomp_post_processes"]``.
        When a subclass ``_run`` method returns a result dict, its
        ``executed`` / ``global_executed`` and ``reason`` fields are mirrored
        into that metadata. Failed runs move the model back to CPU but do not
        append metadata.

        Args:
            quantized_model (nn.Module):
                The quantized model on CPU.  Linear layers that were
                quantized have already been replaced with quantized
                inference layers (e.g. ``GPTQLinear``, ``DoubleBinaryLinear``).
                The process may modify the model in-place.
            model_config (ModelConfig):
                The model configuration (provides access to tokenizer,
                model id/path, device, etc.).
        """
        context = f"{type(self).__name__}.run"
        quantized_model = prepare_quantized_model_for_post_process(
            quantized_model,
            model_config,
            context,
        )

        run_result = None
        try:
            run_result = self._run(quantized_model, model_config)
        finally:
            if hasattr(quantized_model, "eval"):
                quantized_model.eval()
            if hasattr(quantized_model, "cpu"):
                quantized_model.cpu()

        quant_config = validate_quantized_model_config(quantized_model, context)
        metadata = self.build_metadata()
        metadata.update(self.build_execution_metadata(run_result))
        append_post_process_metadata(quant_config, [metadata])

    @abstractmethod
    def _run(
        self,
        quantized_model: nn.Module,
        model_config: ModelConfig,
    ) -> dict | None:
        """Run the post-process algorithm body (implemented by subclasses).

        Called by :meth:`run` after the input model has been moved to CPU and
        its ``quantization_config`` validated.  Implementations may move the
        model to GPU for computation and modify it in-place; :meth:`run`
        restores it to ``eval()`` on CPU afterwards (even if this method
        raises), so subclasses do not need to normalise the device themselves.

        Subclasses implement this method, not :meth:`run`. Returning ``None``
        is valid. Returning a dict lets the base class copy ``executed`` /
        ``global_executed`` and ``reason`` into the audit metadata.

        Args:
            quantized_model (nn.Module):
                The quantized model on CPU.  Linear layers that were
                quantized have already been replaced with quantized
                inference layers (e.g. ``GPTQLinear``, ``DoubleBinaryLinear``).
                The process may modify the model in-place.
            model_config (ModelConfig):
                The model configuration (provides access to tokenizer,
                model id/path, device, etc.).
        """

    def build_metadata(self) -> dict:
        """Build JSON-serializable audit metadata for this post-process.

        The returned dict is appended to
        ``quantization_config["onecomp_post_processes"]`` and written to
        ``config.json`` by model save paths, so users can inspect which
        post-processes (and with which hyper-parameters) were applied to a
        saved checkpoint.

        A dataclass field can opt out by setting ``metadata={"persist": False}``.
        This supports runtime-only objects without attempting to copy or
        serialize them. The ``json`` round-trip with ``default=str`` normalises
        tuples to lists and coerces any remaining non-serializable field to a
        string here, instead of letting ``model.save_pretrained()`` raise after
        the (expensive) post-process has already run.
        """
        process_config = {
            data_field.name: _serialize_metadata_value(getattr(self, data_field.name))
            for data_field in fields(self)
            if data_field.name != "name"
            and not data_field.name.startswith("_")
            and data_field.metadata.get("persist", True) is not False
        }
        return {
            "name": self.name or type(self).__name__,
            "class": type(self).__name__,
            "config": json.loads(json.dumps(process_config, default=str)),
        }

    def build_execution_metadata(self, run_result) -> dict:
        """Build audit metadata derived from an optional ``_run`` result.

        Post-process implementations historically returned ``None``. Newer
        implementations may return a small result dict such as
        ``{"global_executed": False, "reason": "not_quantized"}``. The audit
        history uses the generic ``executed`` name, while still accepting the
        GlobalPTQ-specific ``global_executed`` key for compatibility with the
        existing core helper result schema.
        """
        metadata = {"executed": True}
        if not isinstance(run_result, dict):
            return metadata

        executed = run_result.get("executed", run_result.get("global_executed"))
        if executed is not None:
            metadata["executed"] = bool(executed)

        if metadata["executed"] is False:
            metadata["reason"] = str(run_result.get("reason", "unknown"))
        elif run_result.get("reason") is not None:
            metadata["reason"] = str(run_result["reason"])

        return metadata
