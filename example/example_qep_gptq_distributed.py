"""

Example: GPTQ (3bit) and QEP with torchrun on multiple GPUs.

Copyright 2025-2026 Fujitsu Ltd.

Author: Yudai Fujimoto

"""
from datetime import datetime
import os
from pathlib import Path

from onecomp import (
    GPTQ, 
    CalibrationConfig, 
    QEPConfig,
    ModelConfig, 
    Runner, 
    setup_logger
)

# Save the main process log to a timestamped file. Other ranks keep the
# default console handler; onecomp.log filters their OneComp messages.
if os.environ.get("RANK", "0") == "0":
    log_dir = Path(".log")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"onecomp-distributed-{datetime.now():%Y%m%d%H%M%S}.log"
    setup_logger(logfile=str(log_file))
else:
    setup_logger()

# Prepare the model
model_config = ModelConfig(
    model_id="/openai/gpt-oss-20b",
    device="cuda"
)

# Configure the quantization method
gptq = GPTQ(wbits=3)

# Configure the runner
runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    qep=True,
    qep_config=QEPConfig(is_distributed=True),
    calibration_config=CalibrationConfig(max_length=2048, num_calibration_samples=128),
)
# NOTE: The calibration settings above are kept compact so the demo runs
# fast and may be insufficient for real quantisation.  For higher quality,
# prefer the CalibrationConfig() defaults
# (max_length=2048, num_calibration_samples=512).


# Run quantization
runner.run()

# Calculate perplexity
# Set True for models to evaluate, False returns None
original_ppl, dequantized_ppl, quantized_ppl = runner.calculate_perplexity(
    original_model=True,
    dequantized_model=False,
    quantized_model=True,
)

# Display perplexity
print(f"Original model perplexity: {original_ppl}")
print(f"Dequantized model perplexity: {dequantized_ppl}")
print(f"Quantized model perplexity: {quantized_ppl}")
