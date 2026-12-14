"""Benchmark one symmetric QEP + JointQ configuration."""

import json
from pathlib import Path

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from onecomp import CalibrationConfig, JointQ, ModelConfig, QEPConfig, Runner


@hydra.main(version_base=None, config_path="conf", config_name="benchmark")
def main(cfg: DictConfig):
    quantizer = JointQ(
        bits=cfg.bits,
        group_size=cfg.group_size,
        symmetric=True,
        regularization_lambda=None,
        regularization_retry_lambda=None,
        calc_quant_error=False,
    )
    runner = Runner(
        model_config=ModelConfig(
            path=to_absolute_path(cfg.model_path), device=cfg.model_device, dtype="bfloat16"
        ),
        quantizer=quantizer,
        calibration_config=CalibrationConfig(**cfg.calibration),
        qep=True,
        qep_config=QEPConfig(**cfg.qep),
    )

    device = torch.device(cfg.model_device)
    runner.run()
    metrics = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    runner.save_quantization_statistics("quantization_statistics.json")
    if cfg.calc_ppl:
        metrics["perplexity"] = runner.benchmark_perplexity(
            original_model=cfg.calc_original_ppl, dequantized_model=True, quantized_model=False
        )
    if cfg.calc_acc:
        metrics["accuracy"] = runner.benchmark_accuracy(
            tasks=["arc_easy", "arc_challenge", "piqa", "winogrande", "hellaswag", "boolq"],
            original_model=cfg.calc_original_acc,
            dequantized_model=True,
            quantized_model=False,
        )
    Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
