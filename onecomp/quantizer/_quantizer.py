"""

Copyright 2025-2026 Fujitsu Ltd.

Author: Keiji Kimura

"""

import math
import time
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, field
from logging import getLogger
from typing import Any, Optional, Union

import torch
from torch.nn import Conv1d, Conv2d, Linear

from onecomp.utils.device import empty_cache


def _safe_cholesky_and_solve(hessian, rhs):
    if hessian.device.type == "mps":
        hessian_cpu = hessian.cpu()
        rhs_cpu = rhs.cpu()
        cholesky = torch.linalg.cholesky(hessian_cpu)
        delta_weight = torch.cholesky_solve(rhs_cpu.t(), cholesky).to(hessian.device)
    else:
        cholesky = torch.linalg.cholesky(hessian)
        delta_weight = torch.cholesky_solve(rhs.t(), cholesky)
    return delta_weight


@dataclass
class QuantizationResult:
    """Base class for quantization results.

    Each quantization method inherits from this class and adds
    method-specific parameters as fields.

    Attributes:
        dequantized_weight: Dequantized weights (FP16).
            None when compute_dequantized_weight() is overridden by subclass.
        quantization_time: Time taken for quantization (seconds).
        output_squared_error: Output squared error (when calc_quant_error=True).
        mean_output_squared_error: Output mean squared error (when calc_quant_error=True).
        weight_squared_error: Weight squared error (when calc_quant_error=True).
        mean_weight_squared_error: Weight mean squared error (when calc_quant_error=True).
        relative_output_squared_error: Output relative squared error
            ||WX^T - ŴX^T||²_F / ||WX^T||²_F (when calc_quant_error=True).
        relative_weight_squared_error: Weight relative squared error
            ||W - Ŵ||²_F / ||W||²_F (when calc_quant_error=True).
    """

    dequantized_weight: torch.Tensor = None

    # Quantization metadata
    quantization_time: float = None

    # Quantization error info (set when calc_quant_error=True)
    output_squared_error: float = None
    mean_output_squared_error: float = None
    weight_squared_error: float = None
    mean_weight_squared_error: float = None
    relative_output_squared_error: float = None
    relative_weight_squared_error: float = None

    def compute_dequantized_weight(self, device: torch.device = None) -> torch.Tensor:
        """Compute and return the dequantized weight.

        Subclasses should override this to recompute dequantized weights
        from quantization parameters (scale, zero_point, assignment, etc.).

        Args:
            device (torch.device): Device to perform computation on.
                If None, computation is performed on the device where
                quantization parameters reside.

        Returns:
            torch.Tensor: Dequantized weight tensor (FP16, CPU).
        """
        if self.dequantized_weight is None:
            raise NotImplementedError(
                "compute_dequantized_weight() is not implemented. "
                "Subclasses must override this method or set dequantized_weight."
            )
        # If not overridden, it returns the weight of the dequantized_weight field.
        return self.dequantized_weight.to(torch.float16).cpu()

    def get_statistics(self) -> dict:
        """Return quantization statistics as a dict for JSON serialization.

        Subclasses can override this to include method-specific statistics.
        """
        return {
            "quantization_time": self.quantization_time,
            "output_squared_error": self.output_squared_error,
            "mean_output_squared_error": self.mean_output_squared_error,
            "weight_squared_error": self.weight_squared_error,
            "mean_weight_squared_error": self.mean_weight_squared_error,
            "relative_output_squared_error": self.relative_output_squared_error,
            "relative_weight_squared_error": self.relative_weight_squared_error,
        }


@dataclass
class Quantizer(metaclass=ABCMeta):
    """Abstract base class for quantizers

    Attributes:
        num_layers (int): The number of layers to be quantized,
            if None, all layers will be quantized.
        calc_quant_error (bool): If True, calculate quantization error.
        bitpack_on_quantize (bool): If True, store quantized weights in a
            bitpacked form during quantization. Default is False.
        exclude_layer_names (list[str]): List of layer names to exclude
            from quantization (exact match).
        include_layer_names (list[str]): List of layer names to include
            for quantization (exact match). If None, all layers are candidates.
        include_layer_keywords (list[str]): List of keywords to match
            layer names for quantization. If any keyword is contained in the
            layer name, the layer is included. If None, all layers are candidates.
        exclude_layer_keywords (list[str]): List of keywords to exclude
            layer names from quantization. If any keyword is contained in the
            layer name, the layer is excluded.
        target_layer_types (tuple): Tuple of layer types to quantize.
            Default is (Linear,).

    Layer Selection Priority:
        1. target_layer_types: Filter by layer type
        2. include_layer_names: If specified, only include exact matches
        3. include_layer_keywords: If specified, only include layers containing any keyword
        4. exclude_layer_names: Exclude exact matches
        5. exclude_layer_keywords: Exclude layers containing any keyword
        6. num_layers: Limit the maximum number of layers

    To create a new Quantizer:
    - Inherit from this class.
    - Must implement the following method: quantize_layer
    - Set flag_calibration to True if calibration data is needed
    - Set flag_hessian to True if the Hessian matrix is needed
    - Set flag_nsamples to True if the sample count used to build the
      Hessian is needed; quantize_layer then also receives ``nsamples``
    - Set flag_xtx to True if X^T X is needed instead of the Hessian;
      quantizers that implement it directly (e.g. JointQ) accept
            precomputed ``matrix_XX`` / ``dim_n``, supplied by chunked
            quantization and activation-free QEP; other paths pass input
            activations for quantize_layer to build X^T X itself

    Examples:
        # Example 1: Exclude lm_head (default behavior)
        quantizer = GPTQ(exclude_layer_names=["lm_head"])

        # Example 2: Quantize only specific layers
        quantizer = GPTQ(
            include_layer_names=["model.layers.0.self_attn.q_proj"]
        )

        # Example 3: Quantize layers containing specific keywords
        quantizer = GPTQ(
            include_layer_keywords=["q_proj", "k_proj", "v_proj"]
        )

        # Example 4: Exclude layers containing specific keywords
        quantizer = GPTQ(
            exclude_layer_keywords=["down_proj", "gate_proj"]
        )

    """

    # Quantizer name (used as a key in results dicts, logs, etc.)
    # If None, automatically set to the class name in __post_init__.
    name: str = None

    # Parameters for the quantizer
    num_layers: int = None
    calc_quant_error: bool = False
    bitpack_on_quantize: bool = False

    # Layer selection parameters
    include_layer_names: list[str] = None  # Layers to explicitly quantize (exact match)
    exclude_layer_names: list[str] = field(default_factory=lambda: ["lm_head"])
    include_layer_keywords: list[str] = None  # Quantize layers containing these keywords
    exclude_layer_keywords: list[str] = field(
        default_factory=lambda: ["per_layer_model_projection"]
    )
    target_layer_types: tuple = field(default_factory=lambda: (Linear,))  # Target layer types

    # Hessian / statistics precision
    # dtype for computing and storing statistics such as X^T X.
    # torch.float32 is sufficient for GPTQ, DBF, etc. torch.float64 is preferred for JointQ.
    hessian_dtype: torch.dtype = torch.float32

    # internal use
    module_to_name: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    flag_calibration: bool = False
    flag_hessian: bool = False
    flag_xtx: bool = False  # Whether X^T X is needed (e.g., JointQ)
    flag_nsamples: bool = False  # Whether nsamples (used in Hessian) is needed (e.g., MDBF)
    flag_qep_supported: bool = True

    def __post_init__(self):
        """__post_init__ method"""

        if self.name is None:
            self.name = type(self).__name__

        self.logger = getLogger(__name__)

    def validate_params(self):
        """Validate quantizer parameters.

        Override in subclasses when parameter validation is required.

        """
        pass

    def quantize(
        self, module, input, output, hessian=None, nsamples=None
    ):  # pylint: disable=redefined-builtin, unused-argument
        """Quantize the layer

        This method is called by the register_forward_hook method of the layer.

        """

        name = self.module_to_name[module]

        # Emitted at DEBUG because Runner emits a `[progress]` INFO line per
        # completed layer (see ``onecomp.utils.quantization_progress``); keep
        # the per-layer "start" signal available under DEBUG for deep dives.
        self.logger.debug("Quantizing layer: %s", name)
        start_time = time.time()
        if hessian is None and self.flag_hessian:
            hessian, nsamples = self.calculate_hessian(module, input)
        elif hessian is None:
            hessian, nsamples = None, None
        extra_kwargs = {}
        if self.flag_nsamples:
            extra_kwargs["nsamples"] = nsamples
        result = self.quantize_layer(module, input, hessian=hessian, **extra_kwargs)
        end_time = time.time()
        if hessian is not None:
            del hessian

        # Backward compatibility: convert Tensor to QuantizationResult
        if isinstance(result, torch.Tensor):
            result = QuantizationResult(dequantized_weight=result)
        result.quantization_time = end_time - start_time

        self.results[name] = result
        empty_cache(module.weight.device)

        if self.calc_quant_error:
            # Record quantization error
            self._record_quantization_error(module, name, input, result)

    def quantize_with_qep(
        self,
        module,
        quant_input_activation,
        original_input_activation=None,
        percdamp=0.01,
        perccorr=0.5,
        hessian=None,
        delta_hatX=None,
        nsamples=None,
    ):  # pylint: disable=too-many-arguments, too-many-positional-arguments
        """Quantize the layer with QEP

        Args:
            module (torch.nn.Module): The layer module
            quant_input_activation (torch.Tensor): The input activations of the quantized layer
            original_input_activation (torch.Tensor): The input activations of the original layer
            hessian (torch.Tensor): The Hessian matrix. When provided by the
                caller (e.g. QEP-arch), ``nsamples`` must also be supplied.
            delta_hatX (torch.Tensor): The cross-term matrix
            nsamples (int, optional): Number of samples used to compute
                ``hessian``. Required when the caller passes a precomputed
                ``hessian`` and the quantizer has ``flag_nsamples=True``,
                or uses ``flag_xtx=True`` without input activations.
                Otherwise inferred from ``calculate_hessian()``.
        """

        name = self.module_to_name[module]

        start_time = time.time()

        # Calculate the Hessian matrix
        if hessian is None and self.flag_hessian:
            hessian, nsamples = self.calculate_hessian(module, quant_input_activation)

        if hessian is not None:
            hessian = hessian.to(dtype=self.hessian_dtype)
        extra_kwargs = {}
        if self.flag_xtx and quant_input_activation is None:
            if hessian is None:
                raise ValueError("QEP requires input activations or a precomputed Hessian.")
            if isinstance(nsamples, bool) or not isinstance(nsamples, int) or nsamples <= 0:
                raise ValueError("QEP with precomputed X^T X requires positive integer nsamples.")
            extra_kwargs["matrix_XX"] = hessian * (nsamples / 2)
            extra_kwargs["dim_n"] = nsamples

        # Adjust the weights to be quantized
        if delta_hatX is not None or original_input_activation is not None:
            self.logger.debug("Adjusting the weight of the layer: %s", name)
            self.adjust_weight(
                module,
                quant_input_activation,
                original_input_activation,
                original_hessian=hessian,
                original_delta_hatX=delta_hatX,
                percdamp=percdamp,
                perccorr=perccorr,
            )
            empty_cache(module.weight.device)

        self.logger.debug("Quantizing layer: %s", name)
        if self.flag_nsamples:
            extra_kwargs["nsamples"] = nsamples
        result = self.quantize_layer(
            module, quant_input_activation, hessian=hessian, **extra_kwargs
        )
        end_time = time.time()
        if hessian is not None:
            del hessian

        # Backward compatibility: convert Tensor to QuantizationResult
        if isinstance(result, torch.Tensor):
            result = QuantizationResult(dequantized_weight=result)
        result.quantization_time = end_time - start_time

        self.results[name] = result
        empty_cache(module.weight.device)

        if self.calc_quant_error:
            # Record quantization error
            self._record_quantization_error(
                module,
                name,
                quant_input_activation,
                result,
            )

    def _record_quantization_error(
        self, module, name, input, result
    ):  # pylint: disable=redefined-builtin
        """Record the quantization error for the layer

        Args:
            module (torch.nn.Module): The layer module
            name (str): The name of the layer
            input (tuple or torch.Tensor): The input to the layer
            result (QuantizationResult): The quantization result
        """
        dequantized_weight = result.compute_dequantized_weight()

        (
            result.output_squared_error,
            result.mean_output_squared_error,
            result.relative_output_squared_error,
        ) = self.calculate_output_quantization_error(module, input, dequantized_weight)

        (
            result.weight_squared_error,
            result.mean_weight_squared_error,
            result.relative_weight_squared_error,
        ) = self.calculate_weight_quantization_error(module, dequantized_weight)

        empty_cache(module.weight.device)

    def adjust_weight(
        self,
        module,
        quant_input_activation,
        original_input_activation,
        original_hessian=None,
        original_delta_hatX=None,
        percdamp=0.01,
        perccorr=0.5,
    ):  # pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals
        """Adjust the weight of the layer"""

        # Get the weight of the layer
        weight = module.weight.data.clone()
        if isinstance(module, Conv2d):
            weight = weight.flatten(1)
        elif isinstance(module, Conv1d):
            weight = weight.t()
        weight = weight.float()

        # Get the Hessian matrix
        # adjust_weight does not need nsamples; discard it for ``flag_nsamples``-aware quantizers.
        if original_hessian is None:
            hessian, _ = self.calculate_hessian(module, quant_input_activation)
        else:
            hessian = original_hessian.to(device=weight.device, dtype=weight.dtype).clone()

        # Calculate delta^T hat_X
        if original_delta_hatX is None:
            delta_hatX = self.calculate_delta_hatX(
                module, quant_input_activation, original_input_activation
            )
        else:
            delta_hatX = original_delta_hatX.to(device=weight.device, dtype=weight.dtype).clone()

        # Dead columns guard
        dead = torch.diag(hessian) == 0
        hessian[dead, dead] = 1
        weight[:, dead] = 0

        # QEP correction
        damp_scale = 1.0
        max_retries = 5
        for attempt in range(max_retries):
            try:
                damp = percdamp * torch.mean(torch.diag(hessian))
                diag = torch.arange(hessian.shape[0], device=hessian.device)
                hessian[diag, diag] += damp
                rhs = weight @ delta_hatX
                delta_weight = _safe_cholesky_and_solve(hessian, rhs).t()
                weight = weight + (perccorr * delta_weight)
                break
            except torch._C._LinAlgError:
                damp_scale *= 10.0
                extra = damp_scale * damp
                hessian[diag, diag] += extra
                self.logger.warning(
                    "Cholesky failed (attempt %d/%d); adding extra damping %.2e",
                    attempt + 1,
                    max_retries,
                    extra,
                )
        else:
            raise RuntimeError(
                "Cholesky decomposition failed after %d damping attempts. "
                "The Hessian may be severely ill-conditioned." % max_retries
            )

        if isinstance(module, Conv1d):
            weight = weight.t()
        module.weight.data = weight.reshape(module.weight.shape).to(module.weight.data.dtype)

    @abstractmethod
    def quantize_layer(
        self, module, input=None, hessian=None
    ) -> Union[torch.Tensor, QuantizationResult]:  # pylint: disable=redefined-builtin
        """Quantize the layer

        Args:
            module (torch.nn.Module): The layer module
            input (tuple or torch.Tensor): The input to the layer
            hessian (torch.Tensor): The Hessian matrix

        Subclasses that set ``flag_nsamples=True`` (e.g. MDBF) must also
        accept an ``nsamples`` keyword argument; ``quantize()`` /
        ``quantize_with_qep()`` pass the sample count returned by
        ``calculate_hessian()`` (or supplied by the caller) only for those
        quantizers. Quantizers that implement ``flag_xtx=True`` directly
        (e.g. JointQ) additionally accept ``matrix_XX`` / ``dim_n``, which only
        chunked quantization and activation-free QEP supply; other paths pass input
        activations instead, leaving quantize_layer to build X^T X itself.

        Returns:
            Union[torch.Tensor, QuantizationResult]:
                Dequantized weight (torch.Tensor),
                or a QuantizationResult object.
        """
        raise NotImplementedError("quantize_layer method is not implemented")

    def _should_quantize_layer(self, name: str, module) -> bool:
        """Determine whether a layer should be quantized.

        Filters layers according to the following priority:

        1. Filter by layer type using target_layer_types
        2. If include_layer_names is specified, only include exact matches
        3. If include_layer_keywords is specified, only include layers containing any keyword
        4. Exclude layers that exactly match exclude_layer_names
        5. Exclude layers containing any keyword in exclude_layer_keywords

        Args:
            name (str): The name of the layer
            module: The layer module

        Returns:
            bool: True if the layer should be quantized, False otherwise
        """

        # 1. Check layer type
        if not isinstance(module, self.target_layer_types):
            return False

        # 2. If include_layer_names is specified, check if name is in the list
        if self.include_layer_names is not None:
            if name not in self.include_layer_names:
                return False

        # 3. If include_layer_keywords is specified, check if name contains any keyword
        if self.include_layer_keywords is not None:
            matched = any(keyword in name for keyword in self.include_layer_keywords)
            if not matched:
                return False

        # 4. Exclude if name exactly matches exclude_layer_names
        if name in self.exclude_layer_names:
            return False

        # 5. Exclude if name contains any keyword in exclude_layer_keywords
        if self.exclude_layer_keywords is not None:
            for keyword in self.exclude_layer_keywords:
                if keyword in name:
                    return False

        return True

    _VLM_TEXT_SUFFIXES = ("language_model", "text_model")

    def _get_text_search_root(self, model):
        """Return (search_root, prefix) restricting to the text submodel.

        For VLMs this finds the
        language_model or text_model submodule and returns it
        For plain CausalLMs the whole model is returned
        """
        for name, mod in model.named_modules():
            if any(name.endswith(s) for s in self._VLM_TEXT_SUFFIXES):
                return mod, name + "."
        return model, ""

    def setup(self, model):
        """Setup the quantizer with the model

        For VLMs (e.g. Gemma3, Qwen3-VL), only language-model submodule
        layers are considered for quantization.  Vision / audio encoder
        layers are automatically excluded.

        For MoE models with fused 3D expert parameters (e.g. Gemma4,),
        expert tensors are automatically unfused into
        per-expert nn.Linear layers before the module scan.

        Args:
            model: The model to be quantized

        """

        self.validate_params()

        from onecomp.utils.unfuse_moe import unfuse_moe_experts

        if unfuse_moe_experts(model, self.logger):
            self.logger.info("Unfused MoE expert tensors into per-expert nn.Linear")

        assert len(self.module_to_name) == 0

        search_root, prefix = self._get_text_search_root(model)
        if prefix:
            self.logger.info("Quantizer restricting to text submodel: %s", prefix.rstrip("."))

        for name, module in search_root.named_modules():
            full_name = prefix + name if prefix else name
            if self._should_quantize_layer(full_name, module):
                self.module_to_name[module] = full_name

            if self.num_layers is not None and len(self.module_to_name) >= self.num_layers:
                break

        if self.num_layers is not None:
            assert len(self.module_to_name) == self.num_layers, (
                f"Expected {self.num_layers} layers to quantize, "
                f"but found {len(self.module_to_name)}"
            )

    def execute_post_processing(self) -> None:
        """Execute the post processing

        With architecture-aware QEP and LPCD, the processed transformer blocks may
        already be on the meta device when this is called, so reading the weights of
        the modules in ``module_to_name`` is not guaranteed to work here.
        """

        # Clear
        self.module_to_name = {}

    # ========================================
    # Save / inference layer (optional override)
    # ========================================

    def get_quant_config(self) -> dict:
        """Return quantization_config dict for saving (used by save_quantized_model).

        Returns the content stored in model.config.quantization_config.
        Override this in quantizers that support save_quantized_model.

        Returns:
            dict: Config dict including ``quant_method``

        Raises:
            NotImplementedError: If this quantizer does not support save_quantized_model
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support save_quantized_model. "
            "Override get_quant_config() and create_inference_layer() to enable saving."
        )

    def create_inference_layer(
        self,
        result: "QuantizationResult",
        linear_module: Linear,
        **kwargs,
    ) -> Linear:
        """Build an inference layer from one entry in quantizer.results
        (used by save_quantized_model).

        Override in quantizers that support save_quantized_model;
        call from_quantization_result on the method's inference layer class and return it.

        Args:
            result: One entry from quantizer.results[name] (a QuantizationResult subclass)
            linear_module: Original Linear layer (used to get bias / device)
            **kwargs: Method-specific options (e.g. pack_weights, use_gemlite)

        Returns:
            Linear: Quantized inference layer (nn.Module)

        Raises:
            NotImplementedError: If this quantizer does not support save_quantized_model
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support save_quantized_model. "
            "Override create_inference_layer() to enable saving."
        )

    def apply_results_to_model(self, model, **kwargs):
        """Replace Linear layers in model with quantized inference layers from self.results.

        Call load_results(filepath) before this, or ensure self.results is already populated.
        **kwargs are passed to create_inference_layer (e.g. pack_weights=True for GPTQ).

        Args:
            model (nn.Module): The model to modify (in place). Typically the base model
                loaded with from_pretrained() so that state_dict keys match.

        Returns:
            None (modifies model in place)

        Example:
            >>> quantizer.load_results("quantization_results.pt")
            >>> quantizer.apply_results_to_model(model, pack_weights=True)
        """
        for name in list(self.results):
            result = self.results[name]
            *parent_path, attr_name = name.split(".")
            parent = model
            for p in parent_path:
                parent = getattr(parent, p)
            linear_module = getattr(parent, attr_name)
            quantized_layer = self.create_inference_layer(
                result=result,
                linear_module=linear_module,
                **kwargs,
            )
            setattr(parent, attr_name, quantized_layer)
            self.logger.debug("Replaced %s with %s", name, quantized_layer.__class__.__name__)
        if self.results:
            first_name = next(iter(self.results))
            *parent_path, attr_name = first_name.split(".")
            parent = model
            for p in parent_path:
                parent = getattr(parent, p)
            layer_class_name = getattr(parent, attr_name).__class__.__name__
            self.logger.info(
                "Replaced %d Linear layers with %s",
                len(self.results),
                layer_class_name,
            )

    # ========================================
    # Save config post-processing hook
    # ========================================

    def finalize_quant_config_for_save(
        self,
        quant_config: dict[str, Any],
        quantized_layer_names: list[str],
        num_hidden_layers: Optional[int] = None,
    ) -> dict[str, Any]:
        """Optional hook to augment quantization_config just before saving.

        Runner builds the common fields (e.g. modules_in_block_to_quantize) and then
        calls this hook so each quantizer can inject method-specific metadata needed
        by downstream consumers (e.g. vLLM plugins).

        Default implementation is a no-op.
        """
        _ = quantized_layer_names
        _ = num_hidden_layers
        return quant_config

    def save_results(self, filepath):
        """Save the quantization results to a file.

        Saves self.results (a dict mapping layer name -> QuantizationResult) to a file.

        Args:
            filepath (str): The path to save the results.
                The .pt extension is recommended.

        Example:
            >>> quantizer.save_results("quantization_results.pt")
        """
        torch.save(self.results, filepath)
        self.logger.info("Saved quantization results to %s", filepath)

    def load_results(self, filepath, *, weights_only=False, allow_unsafe_deserialization=False):
        """Load the quantization results from a file into self.results.

        Loads saved quantization results and stores them in self.results.

        .. warning::
            With ``weights_only=False`` this method deserializes arbitrary
            Python objects via ``torch.load`` / ``pickle``, so a maliciously
            crafted file can execute code during deserialization (CWE-502).
            Only load result files you produced yourself or obtained from a
            fully trusted source, and set ``allow_unsafe_deserialization=True``
            to acknowledge the risk.

        Args:
            filepath (str): The path to load the results from.
            weights_only (bool): If True, only load tensor weights (safer but limited).
                Default is False to support loading QuantizationResult objects.
            allow_unsafe_deserialization (bool): Required to be True when
                ``weights_only`` is False, to acknowledge the
                unsafe-deserialization risk. Ignored when ``weights_only`` is
                True (that path is safe). Defaults to False.

        Returns:
            dict: A dict mapping layer name -> QuantizationResult (same reference as self.results).

        Raises:
            ValueError: If ``weights_only`` is False and
                ``allow_unsafe_deserialization`` is not True.

        Example:
            >>> quantizer = JointQ()
            >>> quantizer.load_results(
            ...     "quantization_results.pt", allow_unsafe_deserialization=True
            ... )
            >>> for layer_name, result in quantizer.results.items():
            ...     print(f"{layer_name}: {result.dequantized_weight.shape}")

        Note:
            Backward compatibility:
            - QuantizationResult subclasses (JointQResult, GPTQResult, etc.)
              require the same class definitions to be available when loading.
            - Loading files saved with older versions may fail if class
              definitions have changed.
        """
        if not weights_only and not allow_unsafe_deserialization:
            raise ValueError(
                f"Refusing to load '{filepath}': loading with weights_only=False "
                "deserializes arbitrary Python objects via pickle and can execute "
                "code embedded in a malicious file (CWE-502). Only load result "
                "files from a fully trusted source, then pass "
                "allow_unsafe_deserialization=True to acknowledge this risk, or "
                "use weights_only=True for the safe (tensors-only) path."
            )
        if not weights_only:
            self.logger.warning(
                "Loading '%s' with weights_only=False; arbitrary code in a "
                "malicious file can execute during deserialization. Ensure this "
                "file comes from a trusted source.",
                filepath,
            )
        self.results = torch.load(filepath, weights_only=weights_only)
        self.logger.info("Loaded quantization results from %s", filepath)
        return self.results

    def calculate_hessian(self, module, input):  # pylint: disable=redefined-builtin
        """Calculate the Hessian matrix for the layer.

        Reference: QEP-dev src/method/test_methods.py (2024/09/23)

        Notes:
        - Processes in batches for memory efficiency
        - Uses scaling for numerical stabilization (not plain X^T X)
        - Assuming tmp is constant across iterations and the loop runs n times:
          H = 2/(tmp * n) * (X^T X)

        Args:
            module (torch.nn.Module): The layer module
            input (tuple): The input to the layer

        Returns:
            tuple[torch.Tensor, int]: ``(hessian, nsamples)``. ``nsamples`` is
            the total number of (batch * seq_len) rows folded into the Hessian.
            Quantizers with ``flag_nsamples=True`` (e.g. MDBF) consume
            this; others ignore it.
        """

        device = module.weight.device

        # Get input activations
        if isinstance(input, tuple):
            input_activations = input[0].detach()
        else:
            input_activations = input.detach()

        assert isinstance(module, Linear)  # TODO: Support other layer types

        # Some architectures (e.g. OPT) reshape hidden_states to 2D
        # (batch*seq, hidden) before linear layers.  Unsqueeze so the
        # batching loop below works uniformly.
        if input_activations.dim() == 2:
            input_activations = input_activations.unsqueeze(0)
        assert len(input_activations.shape) == 3  # (batch_size, seq_len, hidden_size)

        hidden_size = input_activations.shape[-1]
        assert hidden_size == module.weight.shape[1]

        # Initialize Hessian
        hessian = torch.zeros((hidden_size, hidden_size), device=device)
        nsamples = 0

        # Process in batches (small batches for memory efficiency)
        batch_size = min(input_activations.shape[0], 8)

        for i in range(0, input_activations.shape[0], batch_size):
            batch_activations = input_activations[i : i + batch_size].to(device).float()
            assert batch_activations.shape[-1] == hidden_size
            batch_activations = batch_activations.reshape((-1, batch_activations.shape[-1]))

            # Transpose to column vectors
            inp = batch_activations.t()

            # Note: Without scaling, this would simply be:
            # hessian += inp @ inp.T

            tmp = batch_activations.shape[0]
            hessian *= nsamples / (nsamples + tmp)
            nsamples += tmp

            # Scaling
            inp_scaled = math.sqrt(2 / nsamples) * inp.float()
            hessian += inp_scaled.matmul(inp_scaled.t())

        return hessian, nsamples

    def calculate_delta_hatX(
        self, module, quant_input_activation, original_input_activation
    ):  # pylint: disable=too-many-locals
        """Calculate delta^T hat_X for the layer.

        delta := original_input_activation - quant_input_activation
        hat_X := quant_input_activation

        Computed using the same method as `calculate_hessian`.

        """
        # TODO: Would it be more efficient to compute together with hessian?

        assert isinstance(module, Linear)  # TODO: Support other layer types

        # Handle 2D activations from architectures that flatten before linears
        if quant_input_activation.dim() == 2:
            quant_input_activation = quant_input_activation.unsqueeze(0)
        if original_input_activation.dim() == 2:
            original_input_activation = original_input_activation.unsqueeze(0)
        assert len(quant_input_activation.shape) == 3
        assert len(original_input_activation.shape) == 3
        assert quant_input_activation.shape == original_input_activation.shape
        # (batch_size, seq_len, hidden_size)

        device = module.weight.device
        hidden_size = quant_input_activation.shape[-1]
        assert hidden_size == module.weight.shape[1]

        # Initialize delta^T hat_X
        delta_hatX = torch.zeros((hidden_size, hidden_size), device=device)
        nsamples = 0

        # Process in batches (small batches for memory efficiency)
        batch_size = min(quant_input_activation.shape[0], 8)

        for i in range(0, quant_input_activation.shape[0], batch_size):
            batch_quant_activations = quant_input_activation[i : i + batch_size].to(device).float()
            batch_original_activations = (
                original_input_activation[i : i + batch_size].to(device).float()
            )
            assert batch_quant_activations.shape[-1] == hidden_size
            assert batch_original_activations.shape[-1] == hidden_size
            assert batch_quant_activations.shape == batch_original_activations.shape
            batch_delta = batch_original_activations - batch_quant_activations
            batch_delta = batch_delta.reshape((-1, hidden_size))
            batch_delta = batch_delta.t()
            batch_quant_activations = batch_quant_activations.reshape((-1, hidden_size))
            batch_quant_activations = batch_quant_activations.t()

            tmp = batch_delta.shape[1]  # num_samples = batch_size * seq_len
            delta_hatX *= nsamples / (nsamples + tmp)
            nsamples += tmp

            # Scale and update delta^T hat_X
            batch_delta_scaled = math.sqrt(2 / nsamples) * batch_delta.float()
            batch_quant_activations_scaled = (
                math.sqrt(2 / nsamples) * batch_quant_activations.float()
            )
            delta_hatX += batch_delta_scaled.matmul(batch_quant_activations_scaled.t())

        return delta_hatX

    def calculate_weight_quantization_error(self, module, dequantized_weight):
        """Calculate the weight quantization error for the layer.

        Computes the difference between original and quantized weights.
        Specifically, computes the squared Frobenius norm:

            ||W - Ŵ||²_F

        Where:
            - W: Original weight (out_features, in_features)
            - Ŵ: Dequantized weight

        Args:
            module (torch.nn.Module): The layer module
            dequantized_weight (torch.Tensor): The dequantized weight

        Returns:
            tuple: (weight_squared_error, mean_weight_squared_error,
                    relative_weight_squared_error)
                - weight_squared_error: Value of ||W - Ŵ||²_F
                - mean_weight_squared_error: MSE (weight_squared_error / num_elements)
                - relative_weight_squared_error: ||W - Ŵ||²_F / ||W||²_F (relative error)
        """
        device = module.weight.data.device
        matrix_W = module.weight.data.detach().to(device)
        matrix_W_hat = dequantized_weight.to(device)

        # Compute ||W||²_F (denominator for relative error)
        weight_norm_squared = torch.sum(matrix_W.double().pow(2)).item()

        # Compute ||W - Ŵ||²_F
        weight_diff = (matrix_W - matrix_W_hat).double()
        weight_diff.pow_(2)
        num_elements = weight_diff.numel()
        weight_squared_error = torch.sum(weight_diff).item()

        # MSE = weight_squared_error / num_elements
        mean_weight_squared_error = weight_squared_error / num_elements

        # Relative error = ||W - Ŵ||²_F / ||W||²_F
        relative_weight_squared_error = (
            weight_squared_error / weight_norm_squared if weight_norm_squared > 0 else None
        )

        return weight_squared_error, mean_weight_squared_error, relative_weight_squared_error

    def calculate_output_quantization_error(
        self, module, input, dequantized_weight
    ):  # pylint: disable=redefined-builtin
        """Calculate the output quantization error for the layer.

        Computes the output difference caused by weight quantization.
        Specifically, computes the squared Frobenius norm for input X:

            ||WX^T - ŴX^T||²_F

        Where:
            - W: Original weight (out_features, in_features)
            - Ŵ: Dequantized weight
            - X: Input activations (batch_size * sequence_length, in_features)

        Args:
            module (torch.nn.Module): The layer module
            input (tuple or torch.Tensor): The input to the layer
            dequantized_weight (torch.Tensor): The dequantized weight

        Returns:
            tuple: (output_squared_error, mean_output_squared_error,
                    relative_output_squared_error)
                - output_squared_error: Value of ||WX^T - ŴX^T||²_F
                - mean_output_squared_error: MSE (output_squared_error / num_elements)
                - relative_output_squared_error: ||WX^T - ŴX^T||²_F / ||WX^T||²_F (relative error)
        """

        if input is None:
            return None, None, None

        # Get input activations
        if isinstance(input, tuple):
            input_activations = input[0].detach()
        else:
            input_activations = input.detach()

        assert len(input_activations.shape) == 3  # (batch_size, seq_len, hidden_size)

        device = module.weight.data.device
        matrix_W = module.weight.data.detach()
        dequantized_weight_device = dequantized_weight.to(device)

        # Flatten to (total_samples, in_features)
        flat_input = input_activations.reshape(-1, input_activations.shape[-1])
        total_samples = flat_input.shape[0]

        # Process in batches for memory efficiency
        batch_size = min(total_samples, 512)

        output_squared_error = 0.0
        original_output_norm_squared = 0.0
        num_elements = 0

        for i in range(0, total_samples, batch_size):
            # batch_X_T: (in_features, batch_size)
            batch_X_T = flat_input[i : i + batch_size].T.to(device)

            # batch_original_output: (out_features, batch_size)
            batch_original_output = matrix_W @ batch_X_T  # computed in float16

            # Accumulate ||WX^T||²_F (denominator for relative error)
            original_output_norm_squared += torch.sum(batch_original_output.double().pow(2)).item()

            # batch_diff: (out_features, batch_size)
            # Compute ||WX^T - ŴX^T||²_F
            batch_diff = batch_original_output
            batch_diff -= dequantized_weight_device @ batch_X_T  # computed in float16
            batch_diff = batch_diff.double()  # convert to double
            batch_diff.pow_(2)  # in-place square

            output_squared_error += torch.sum(batch_diff).item()
            num_elements += batch_diff.numel()

            del batch_diff, batch_X_T

        empty_cache(device)

        # MSE = output_squared_error / (out_features * total_samples)
        mean_output_squared_error = output_squared_error / num_elements

        # Relative error = ||WX^T - ŴX^T||²_F / ||WX^T||²_F
        relative_output_squared_error = (
            output_squared_error / original_output_norm_squared
            if original_output_norm_squared > 0
            else None
        )

        return output_squared_error, mean_output_squared_error, relative_output_squared_error


@dataclass
class ResultLoader(Quantizer):
    """Loader for reading saved quantization results.

    Does not perform any quantization (`setup()` selects 0 target layers).
    Primary use case is loading pre-saved `results`.

    Example:
        >>> from onecomp.quantizer import ResultLoader
        >>> loader = ResultLoader(results_file="quantization_results.pt")
        >>> loader.results.keys()
    """

    # Optional: load precomputed results at initialization time
    results_file: str = None
    weights_only: bool = False
    # Required to be True when weights_only is False, to acknowledge the
    # unsafe-deserialization risk of torch.load(weights_only=False) (CWE-502).
    allow_unsafe_deserialization: bool = False

    # Ensure no layers are selected for quantization by default
    target_layer_types: tuple = field(default_factory=tuple)

    # Explicitly no calibration / no hessian by default
    flag_calibration: bool = False
    flag_hessian: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.results_file is not None:
            self.load_results(
                self.results_file,
                weights_only=self.weights_only,
                allow_unsafe_deserialization=self.allow_unsafe_deserialization,
            )

    def setup(self, model):  # pylint: disable=unused-argument
        """Select no layers (no-op).

        Ensures module_to_name is empty, since Runner is expected to call `setup()`.
        """
        self.module_to_name = {}

    def quantize_layer(
        self,
        module,
        input=None,
        hessian=None,  # pylint: disable=redefined-builtin, unused-argument
    ) -> Union[torch.Tensor, QuantizationResult]:
        """Raise error if called.

        ResultLoader is not intended to perform quantization,
        so calling this method raises an error.
        """
        raise RuntimeError(
            "ResultLoader.quantize_layer() should not be called. "
            "This class is intended only for loading precomputed results."
        )
