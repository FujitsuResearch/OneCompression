"""Diffusion mask ID resolution and Runner integration without model downloads.

Copyright 2025-2026 Fujitsu Ltd.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from onecomp import CalibrationConfig, ModelConfig, Runner
from onecomp.calibration import prepare_diffusion_calibration_dataset
from onecomp.quantizer.gptq import GPTQ


@pytest.fixture
def clean_loader(monkeypatch):
    inputs = {
        "input_ids": torch.tensor([[1, 3, 4, 5, 6, 7, 8, 0]]).repeat(16, 1),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]]).repeat(16, 1),
    }
    loader = MagicMock(return_value=inputs)
    monkeypatch.setattr(
        "onecomp.calibration.calibration_data_loader.prepare_calibration_dataset", loader
    )
    return loader


def _tokenizer(mask_token_id):
    return SimpleNamespace(mask_token_id=mask_token_id, all_special_ids=[0, 1])


def _model(mask_token_id):
    return SimpleNamespace(config=SimpleNamespace(mask_token_id=mask_token_id))


def _assert_mask_id(result, clean, expected):
    changed = result["input_ids"] != clean["input_ids"]
    assert changed.any()
    assert (result["input_ids"][changed] == expected).all()


@pytest.mark.parametrize(
    "explicit_id, tokenizer_id, model_id, expected",
    [
        (29, 31, 30, 29),
        (0, 31, 30, 0),
        (None, 31, 30, 31),
        (None, 0, 30, 0),
        (None, None, 30, 30),
    ],
    ids=["explicit", "explicit-zero", "tokenizer", "tokenizer-zero", "model-fallback"],
)
def test_mask_id_resolution(clean_loader, explicit_id, tokenizer_id, model_id, expected):
    result = prepare_diffusion_calibration_dataset(
        _tokenizer(tokenizer_id),
        "cpu",
        CalibrationConfig(),
        _model(model_id),
        mask_token_id=explicit_id,
    )

    _assert_mask_id(result, clean_loader.return_value, expected)


@pytest.mark.parametrize(
    "model", [None, SimpleNamespace(), SimpleNamespace(config=None), _model(None)]
)
def test_missing_mask_id_explains_how_to_set_it(clean_loader, model):
    with pytest.raises(
        ValueError, match=r"Could not determine mask_token_id.*Runner\(mask_token_id"
    ):
        prepare_diffusion_calibration_dataset(_tokenizer(None), "cpu", CalibrationConfig(), model)

    clean_loader.assert_not_called()


@pytest.mark.parametrize("invalid_id", [-1, True, False, 1.5, "31"])
@pytest.mark.parametrize("source", ["explicit", "tokenizer", "model"])
def test_invalid_selected_id_is_not_silently_replaced(clean_loader, invalid_id, source):
    explicit_id = invalid_id if source == "explicit" else None
    tokenizer_id = invalid_id if source == "tokenizer" else (31 if source == "explicit" else None)
    model_id = invalid_id if source == "model" else 30

    with pytest.raises(ValueError, match="mask_token_id must be a non-negative integer"):
        prepare_diffusion_calibration_dataset(
            _tokenizer(tokenizer_id),
            "cpu",
            CalibrationConfig(),
            _model(model_id),
            mask_token_id=explicit_id,
        )

    clean_loader.assert_not_called()


def test_masking_is_reproducible_and_preserves_clean_inputs(clean_loader):
    clean = clean_loader.return_value
    original_ids = clean["input_ids"].clone()
    rng_state = torch.random.get_rng_state().clone()
    config = CalibrationConfig(seed=7)

    first = prepare_diffusion_calibration_dataset(_tokenizer(None), "cpu", config, _model(30))
    second = prepare_diffusion_calibration_dataset(_tokenizer(None), "cpu", config, _model(30))

    assert torch.equal(first["input_ids"], second["input_ids"])
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert torch.equal(clean["input_ids"], original_ids)
    assert torch.equal(first["attention_mask"], clean["attention_mask"])
    assert torch.equal(first["input_ids"][:, [0, 7]], original_ids[:, [0, 7]])
    _assert_mask_id(first, clean, 30)


@pytest.mark.parametrize("mask_token_id, expected", [(None, 30), (29, 29), (0, 0)])
def test_runner_passes_mask_id_to_diffusion_calibration(
    clean_loader, monkeypatch, mask_token_id, expected
):
    config = ModelConfig(model_id="test/model", device="cpu", diffusion=True)
    monkeypatch.setattr(config, "load_tokenizer", lambda: _tokenizer(None))
    runner = Runner(model_config=config, quantizer=GPTQ(wbits=4), mask_token_id=mask_token_id)
    runner.check()

    result = runner.prepare_calibration_dataset("cpu", model=_model(30))

    _assert_mask_id(result, clean_loader.return_value, expected)


def test_runner_without_resolvable_mask_id_raises(clean_loader, monkeypatch):
    config = ModelConfig(model_id="test/model", device="cpu", diffusion=True)
    monkeypatch.setattr(config, "load_tokenizer", lambda: _tokenizer(None))
    runner = Runner(model_config=config, quantizer=GPTQ(wbits=4))

    with pytest.raises(ValueError, match=r"Runner\(mask_token_id"):
        runner.prepare_calibration_dataset("cpu", model=_model(None))

    clean_loader.assert_not_called()


def test_non_diffusion_calibration_is_unchanged(monkeypatch):
    config = ModelConfig(model_id="test/model", device="cpu")
    tokenizer = _tokenizer(None)
    monkeypatch.setattr(config, "load_tokenizer", lambda: tokenizer)
    ordinary_loader = MagicMock(return_value={"input_ids": torch.tensor([[1, 3, 0]])})
    diffusion_loader = MagicMock()
    monkeypatch.setattr("onecomp.runner.prepare_calibration_dataset", ordinary_loader)
    monkeypatch.setattr("onecomp.runner.prepare_diffusion_calibration_dataset", diffusion_loader)
    runner = Runner(model_config=config, quantizer=GPTQ(wbits=4), mask_token_id=29)
    model = _model(None)

    result = runner.prepare_calibration_dataset("cpu", model=model)

    assert result is ordinary_loader.return_value
    ordinary_loader.assert_called_once_with(
        tokenizer=tokenizer,
        device="cpu",
        calibration_config=runner.calibration_config,
        logger=runner.logger,
        model=model,
    )
    diffusion_loader.assert_not_called()
