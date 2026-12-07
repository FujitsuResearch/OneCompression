import torch
from onecomp import GPTQ, CalibrationConfig, ModelConfig, Runner, setup_logger

# Set up logger (output logs to stdout)
setup_logger()

# Prepare the model
PROMPT = "Fujitsu is"
DEVICE = "cuda:0"

model_config = ModelConfig(
    model_id="inclusionAI/LLaDA2.1-mini",
    device=DEVICE,
    dtype="bfloat16",
    diffusion=True,
)

# Configure the quantization method
gptq = GPTQ(wbits=4)


# Configure the runner
runner = Runner(
    model_config=model_config,
    quantizer=gptq,
    calibration_config=CalibrationConfig(max_length=512, num_calibration_samples=64),
    qep=False,
)

# NOTE: The calibration settings above are kept compact so the demo runs
# tion.  For higher quality,
# prefer the CalibrationConfig() defaults
# (max_length=2048, num_calibration_samples=512).
# For qep=False runs with large calibration data, also pass ``batch_size``
# as a CalibrationConfig argument, e.g.
#   CalibrationConfig(
#       max_length=2048,
#       num_calibration_samples=512,
#       batch_size=128,
#   )
# so that Runner.quantize_with_calibration_chunked runs instead of a
# single all-at-once forward pass.


# Run quantization
runner.run()

quantized_model, tokenizer = runner.create_quantized_model()
quantized_model = quantized_model.to(DEVICE).eval()

input = tokenizer(PROMPT, return_tensors="pt").to(DEVICE)["input_ids"]

with torch.no_grad():
    output = quantized_model.generate(input, gen_length=32)
    print(tokenizer.decode(output[0], skip_special_tokens=True))
