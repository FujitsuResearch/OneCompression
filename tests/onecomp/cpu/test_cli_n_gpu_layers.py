"""Unit tests for ``--n-gpu-layers`` in ``onecomp-gguf`` (no llama.cpp runtime needed).

Copyright 2025-2026 Fujitsu Ltd.
"""

import importlib

import pytest


class _FakeModel:
    """Stands in for LlamaCppModel and records its constructor kwargs."""

    calls = []

    def __init__(self, gguf_path, **kwargs):
        self.gguf_path = gguf_path
        self.kwargs = kwargs
        _FakeModel.calls.append(kwargs)

    def generate(self, prompt, **kwargs):  # pylint: disable=unused-argument
        return ""


@pytest.fixture(name="fake_model")
def _fake_model(monkeypatch):
    import onecomp.cpu.inference as inference

    _FakeModel.calls = []
    monkeypatch.setattr(inference, "LlamaCppModel", _FakeModel)
    return _FakeModel


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["run", "--gguf", "m.gguf", "--prompt", "hi"], 0),
        (["run", "--gguf", "m.gguf", "--prompt", "hi", "--n-gpu-layers", "-1"], -1),
        (["run", "--gguf", "m.gguf", "--prompt", "hi", "--n-gpu-layers", "12"], 12),
    ],
)
def test_run_forwards_n_gpu_layers(fake_model, argv, expected):
    from onecomp.cpu.cli import main

    assert main(argv) == 0
    assert fake_model.calls[-1]["n_gpu_layers"] == expected


def test_perplexity_forwards_n_gpu_layers(fake_model, monkeypatch):
    # ``onecomp.cpu.eval`` re-exports functions with the same names as its submodules.
    ppl = importlib.import_module("onecomp.cpu.eval.perplexity")

    fake_model.tokenize = lambda self, text, add_bos=True: [1, 2, 3]
    monkeypatch.setattr(ppl, "perplexity_from_tokens", lambda *a, **k: None)

    ppl.perplexity("m.gguf", "text", n_gpu_layers=-1)
    assert fake_model.calls[-1]["n_gpu_layers"] == -1


def test_benchmark_forwards_n_gpu_layers(fake_model, monkeypatch):
    bench = importlib.import_module("onecomp.cpu.eval.benchmark")

    monkeypatch.setattr(bench, "benchmark_model", lambda *a, **k: None)

    bench.benchmark("m.gguf", n_gpu_layers=-1, runs=1)
    assert fake_model.calls[-1]["n_gpu_layers"] == -1


@pytest.mark.parametrize("command", ["ppl", "bench", "serve"])
def test_parsers_accept_n_gpu_layers(command):
    import argparse

    from onecomp.cpu import cli

    sub = argparse.ArgumentParser().add_subparsers()
    adders = {
        "ppl": cli._add_ppl_parser,  # pylint: disable=protected-access
        "bench": cli._add_bench_parser,  # pylint: disable=protected-access
        "serve": cli._add_serve_parser,  # pylint: disable=protected-access
    }
    parser = adders[command](sub)
    required = {
        "ppl": ["--gguf", "m.gguf", "--text", "x"],
        "bench": ["--gguf", "m.gguf"],
        "serve": ["--model", "m.gguf"],
    }[command]

    assert parser.parse_args(required).n_gpu_layers == 0
    assert parser.parse_args(required + ["--n-gpu-layers", "-1"]).n_gpu_layers == -1
