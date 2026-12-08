"""Unit tests for ``Runner.check()`` parameter validation.

These tests exercise only the configuration validation path
(``Runner.check()``) and therefore do not require a GPU or model
loading.

Copyright 2025-2026 Fujitsu Ltd.
"""

import pytest

from onecomp import CalibrationConfig, ModelConfig, Runner
from onecomp.quantizer.autobit import AutoBitQuantizer
from onecomp.quantizer.gptq import GPTQ
from onecomp.quantizer.jointq import JointQ


def _model_config() -> ModelConfig:
    return ModelConfig(
        model_id="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        device="cuda:0",
    )


class TestRunnerCheckQEPSupport:
    """Validate QEP support for standalone and candidate quantizers."""

    def test_jointq_with_qep_true_passes_check(self):
        """JointQ supports Runner's QEP workflow."""
        runner = Runner(
            model_config=_model_config(),
            quantizer=JointQ(bits=4, group_size=128),
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
            qep=True,
        )

        runner.check()

    @pytest.mark.parametrize(
        ("qep", "settings", "warn"),
        [
            (True, {}, True),
            (True, {"regularization_retry_lambda": None}, False),
            (True, {"regularization_retry_threshold": None}, False),
            (
                True,
                {
                    "regularization_lambda_by_layer": {"down_proj": 0.0},
                    "regularization_retry_lambda": None,
                },
                False,
            ),
            (True, {"regularization_lambda": 0.1, "regularization_retry_lambda": None}, True),
            (
                True,
                {
                    "regularization_lambda_by_layer": {"gate_proj": 0.1},
                    "regularization_retry_lambda": None,
                },
                True,
            ),
            (False, {"regularization_lambda": 0.1}, False),
        ],
        ids=[
            "default-retry",
            "no-retry-lambda",
            "no-retry-threshold",
            "zero-override",
            "global-lambda",
            "layer-override",
            "no-qep",
        ],
    )
    @pytest.mark.parametrize("autobit", [False, True])
    def test_jointq_qep_regularization_warning(self, caplog, qep, settings, warn, autobit):
        jointq = JointQ(bits=4, **settings)
        quantizer = (
            AutoBitQuantizer(
                quantizers=[GPTQ(wbits=4), jointq, JointQ(bits=2, **settings)],
                enable_fused_groups=False,
            )
            if autobit
            else jointq
        )
        runner = Runner(model_config=_model_config(), quantizer=quantizer, qep=qep)

        runner.check()

        warnings = [
            message for message in caplog.messages if "QEP with JointQ regularization" in message
        ]
        assert len(warnings) == int(warn)
        if warn:
            assert "QEP-corrected weights" in warnings[0]
            assert "regularization_retry_lambda=None" in warnings[0]
        for setting, value in settings.items():
            assert getattr(jointq, setting) == value

    def test_jointq_with_qep_false_passes_check(self):
        """JointQ + qep=False is the supported configuration."""
        runner = Runner(
            model_config=_model_config(),
            quantizer=JointQ(bits=4, group_size=128),
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
            qep=False,
        )
        runner.check()

    def test_gptq_with_qep_true_passes_check(self):
        """GPTQ supports QEP, so check() must pass."""
        runner = Runner(
            model_config=_model_config(),
            quantizer=GPTQ(wbits=4, groupsize=128),
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
            qep=True,
        )
        runner.check()

    def test_autobit_with_jointq_candidate_and_qep_true_passes(self):
        """AutoBit can delegate QEP to GPTQ and JointQ candidates."""
        autobit = AutoBitQuantizer(
            quantizers=[GPTQ(wbits=4), JointQ(bits=2)],
            target_bit=3.0,
            enable_fused_groups=False,
        )
        runner = Runner(
            model_config=_model_config(),
            quantizer=autobit,
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
            qep=True,
        )

        runner.check()

    @pytest.mark.parametrize("autobit", [False, True])
    def test_quantizer_without_qep_support_raises(self, autobit):
        quantizer = GPTQ(wbits=4, flag_qep_supported=False)
        if autobit:
            quantizer = AutoBitQuantizer(quantizers=[quantizer, GPTQ(wbits=2)])
        runner = Runner(
            model_config=_model_config(),
            quantizer=quantizer,
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
            qep=True,
        )
        with pytest.raises(ValueError, match="does not support QEP"):
            runner.check()

    def test_autobit_with_only_gptq_candidates_and_qep_true_passes(self):
        """AutoBit with only QEP-compatible candidates must pass."""
        autobit = AutoBitQuantizer(
            quantizers=[GPTQ(wbits=4), GPTQ(wbits=2)],
            target_bit=3.0,
        )
        runner = Runner(
            model_config=_model_config(),
            quantizer=autobit,
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
            qep=True,
        )
        runner.check()


@pytest.mark.parametrize("qep", [False, True])
@pytest.mark.parametrize("autobit", [False, True])
def test_lpcd_rejects_jointq(qep, autobit):
    quantizer = JointQ(bits=4)
    if autobit:
        quantizer = AutoBitQuantizer(
            quantizers=[GPTQ(wbits=4), quantizer], enable_fused_groups=False
        )
    runner = Runner(model_config=_model_config(), quantizer=quantizer, qep=qep, lpcd=True)
    with pytest.raises(ValueError, match="JointQ does not support LPCD"):
        runner.check()


@pytest.mark.parametrize("qep", [False, True])
def test_lpcd_accepts_gptq(qep):
    runner = Runner(model_config=_model_config(), quantizer=GPTQ(wbits=4), qep=qep, lpcd=True)
    runner.check()


class TestRunnerCheckMPS:
    """MPS-specific validation in ``Runner.check()``."""

    @staticmethod
    def _mps_model_config() -> ModelConfig:
        return ModelConfig(
            model_id="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
            device="mps",
        )

    def test_autobit_dbf_only_target_on_mps_raises(self):
        """Ultra-low target_bit triggers DBF-only path; must fail on MPS."""
        autobit = AutoBitQuantizer(
            quantizers=[GPTQ(wbits=4), GPTQ(wbits=2)],
            target_bit=1.5,
            auto_dbf=True,
        )
        runner = Runner(
            model_config=self._mps_model_config(),
            quantizer=autobit,
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
        )

        with pytest.raises(ValueError, match=r"DBF fallback is not supported on MPS"):
            runner.check()

    def test_autobit_low_target_on_mps_with_auto_dbf_disabled_passes(self):
        """auto_dbf=False skips DBF fallback even for low target_bit."""
        autobit = AutoBitQuantizer(
            quantizers=[GPTQ(wbits=4), GPTQ(wbits=2)],
            target_bit=1.5,
            auto_dbf=False,
        )
        runner = Runner(
            model_config=self._mps_model_config(),
            quantizer=autobit,
            calibration_config=CalibrationConfig(max_length=128, num_calibration_samples=8),
        )
        runner.check()

    def test_batch_size_is_not_supported_on_mps(self):
        """MPS rejects chunked calibration requested via batch_size."""
        runner = Runner(
            model_config=self._mps_model_config(),
            quantizer=GPTQ(wbits=4, groupsize=128),
            calibration_config=CalibrationConfig(batch_size=2),
        )

        with pytest.raises(
            ValueError, match=r"MPS quantization does not support calibration_config\.batch_size"
        ):
            runner.check()
