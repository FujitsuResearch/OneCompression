"""Tests for the private GlobalPTQ quantization training state."""

import pytest
import torch
import torch.nn as nn


def test_training_state_exposes_read_only_public_module_view(monkeypatch):
    from onecomp import QuantizationTrainingState
    from onecomp.post_process._global_ptq import gptq_adapter
    from onecomp.post_process._global_ptq.training_state import _QuantizationTrainingState

    module = nn.Linear(2, 2)

    def setup(_modules, _device):
        module._opt_scales = nn.Parameter(torch.ones(1))
        module._opt_zeros = nn.Parameter(torch.zeros(1))
        return {}, [module._opt_scales, module._opt_zeros]

    monkeypatch.setattr(gptq_adapter, "setup_gptq_differentiable", setup)
    state = _QuantizationTrainingState("gptq", [("layer", module)], {})

    state.setup(torch.device("cpu"))
    module_state = state.module_states[0]

    assert isinstance(state, QuantizationTrainingState)
    assert module_state.name == "layer"
    assert module_state.module is module
    assert module_state.values == {
        "scale": module._opt_scales,
        "offset": module._opt_zeros,
    }
    with pytest.raises(TypeError):
        module_state.values["other"] = torch.ones(1)


def test_factory_decorates_complete_training_state_lifecycle(monkeypatch):
    from onecomp import decorate_quantization_training_state
    from onecomp.post_process._global_ptq import gptq_adapter
    from onecomp.post_process._global_ptq.training_state import _QuantizationTrainingState

    monkeypatch.setattr(
        gptq_adapter, "setup_gptq_differentiable", lambda _modules, _device: ({}, [])
    )
    default_state = _QuantizationTrainingState(
        "gptq",
        [],
        {},
    )
    events = []

    class RecordingState:
        method = default_state.method

        @property
        def module_states(self):
            return default_state.module_states

        def setup(self, device, *, ste_k=2.0):
            events.append(("setup", device, ste_k))
            return default_state.setup(device, ste_k=ste_k)

        def update_parameter_groups(self, groups):
            events.append("groups")
            return default_state.update_parameter_groups(groups)

        def snapshot(self):
            events.append("snapshot")
            return default_state.snapshot()

        def restore_snapshot(self, state):
            events.append("restore")
            default_state.restore_snapshot(state)

        def prepare_evaluation(self, **kwargs):
            events.append(("evaluate", kwargs))
            default_state.prepare_evaluation(**kwargs)

        def resume_training(self):
            events.append("resume")
            default_state.resume_training()

        def commit(self):
            events.append("commit")
            default_state.commit()

        def rollback(self, state):
            events.append("rollback")
            default_state.rollback(state)

        def cleanup(self):
            events.append("cleanup")
            default_state.cleanup()

    def factory(state, module_states):
        assert state is default_state
        assert module_states == default_state.module_states
        return RecordingState()

    state = decorate_quantization_training_state(default_state, factory)
    snapshot = state.snapshot()
    primary, binary = state.setup(torch.device("cpu"), ste_k=3.0)
    groups = state.update_parameter_groups([])
    state.prepare_evaluation(materialize_dbf=True)
    state.resume_training()
    state.restore_snapshot(snapshot)
    state.commit()
    state.rollback(snapshot)
    state.cleanup()

    assert primary == binary == groups == []
    assert events == [
        "snapshot",
        ("setup", torch.device("cpu"), 3.0),
        "groups",
        ("evaluate", {"materialize_dbf": True}),
        "resume",
        "restore",
        "commit",
        "rollback",
        "cleanup",
    ]


@pytest.mark.parametrize(
    "method,optimize_binary,materialize_dbf,expected",
    [
        (
            "gptq",
            False,
            False,
            [
                "save",
                "setup",
                "write",
                "restore:False",
                "resume",
                "write",
                "load",
                "restore:True",
            ],
        ),
        (
            "dbf",
            False,
            True,
            [
                "save",
                "setup",
                "write",
                "restore:False",
                "resume",
                "write",
                "load",
                "write",
                "write",
                "restore:True",
            ],
        ),
        (
            "mdbf",
            True,
            False,
            [
                "save",
                "setup:True:3.0",
                "write_amp",
                "write_binary",
                "restore:False",
                "resume",
                "write_amp",
                "write_binary",
                "load",
                "restore:True",
            ],
        ),
    ],
)
def test_training_state_lifecycle_order(
    monkeypatch,
    method,
    optimize_binary,
    materialize_dbf,
    expected,
):
    from onecomp.post_process._global_ptq import (
        dbf_adapter,
        gptq_adapter,
        mdbf_adapter,
    )
    from onecomp.post_process._global_ptq.training_state import (
        _QuantizationTrainingState,
    )

    events = []
    parameter = nn.Parameter(torch.ones(1))
    snapshot = {"initial": True}

    if method == "gptq":
        monkeypatch.setattr(
            gptq_adapter, "save_gptq_state", lambda _modules: events.append("save") or snapshot
        )
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_differentiable",
            lambda _modules, _device: (events.append("setup") or {}, [parameter]),
        )
        monkeypatch.setattr(
            gptq_adapter, "write_back_gptq_params", lambda _modules: events.append("write")
        )
        monkeypatch.setattr(
            gptq_adapter, "load_gptq_state", lambda _modules, _state: events.append("load")
        )
        monkeypatch.setattr(
            gptq_adapter,
            "setup_gptq_forwards_only",
            lambda _modules, _forwards: events.append("resume"),
        )
        monkeypatch.setattr(
            gptq_adapter,
            "restore_gptq_original",
            lambda _modules, _forwards, cleanup=False: events.append(f"restore:{cleanup}"),
        )
    elif method == "dbf":
        monkeypatch.setattr(
            dbf_adapter, "save_dbf_state", lambda _modules: events.append("save") or snapshot
        )
        monkeypatch.setattr(
            dbf_adapter,
            "setup_dbf_differentiable",
            lambda _modules: (events.append("setup") or {}, [parameter]),
        )
        monkeypatch.setattr(
            dbf_adapter, "write_back_dbf_scaling", lambda _modules: events.append("write")
        )
        monkeypatch.setattr(
            dbf_adapter, "load_dbf_state", lambda _modules, _state: events.append("load")
        )
        monkeypatch.setattr(
            dbf_adapter,
            "setup_dbf_forwards_only",
            lambda _modules, _forwards: events.append("resume"),
        )
        monkeypatch.setattr(
            dbf_adapter,
            "restore_dbf_original",
            lambda _modules, _forwards, cleanup=False: events.append(f"restore:{cleanup}"),
        )
    else:
        monkeypatch.setattr(
            mdbf_adapter, "save_mdbf_state", lambda _modules: events.append("save") or snapshot
        )
        monkeypatch.setattr(
            mdbf_adapter,
            "setup_mdbf_differentiable",
            lambda _modules, optimize_binary, ste_k: (
                events.append(f"setup:{optimize_binary}:{ste_k}") or {},
                [parameter],
                [parameter],
            ),
        )
        monkeypatch.setattr(
            mdbf_adapter, "write_back_mdbf_amp", lambda _modules: events.append("write_amp")
        )
        monkeypatch.setattr(
            mdbf_adapter, "write_back_mdbf_binary", lambda _modules: events.append("write_binary")
        )
        monkeypatch.setattr(
            mdbf_adapter, "load_mdbf_state", lambda _modules, _state: events.append("load")
        )
        monkeypatch.setattr(
            mdbf_adapter,
            "setup_mdbf_forwards_only",
            lambda _modules, _forwards: events.append("resume"),
        )
        monkeypatch.setattr(
            mdbf_adapter,
            "restore_mdbf_original",
            lambda _modules, _forwards, cleanup=False: events.append(f"restore:{cleanup}"),
        )

    state = _QuantizationTrainingState(
        method,
        [],
        {},
        optimize_binary=optimize_binary,
    )
    assert state.snapshot() is snapshot
    primary, binary = state.setup(torch.device("cpu"), ste_k=3.0)
    assert primary == [parameter]
    assert binary == ([parameter] if method == "mdbf" else [])

    state.prepare_evaluation(materialize_dbf=materialize_dbf)
    state.resume_training()
    state.commit()
    state.rollback(snapshot)
    state.cleanup()

    assert events == expected


def test_dbf_evaluation_restores_trainable_parameter_identity():
    from onecomp.post_process._global_ptq.dbf_adapter import find_dbf_modules
    from onecomp.post_process._global_ptq.training_state import (
        _QuantizationTrainingState,
    )
    from tests.onecomp.post_process.test_global_ptq_dbf_adapter import _TinyDBFModel

    model = _TinyDBFModel()
    modules = find_dbf_modules(model)
    state = _QuantizationTrainingState("dbf", modules, {})
    parameters, _ = state.setup(torch.device("cpu"))
    optimizer_parameter_ids = {id(parameter) for parameter in parameters}

    state.prepare_evaluation(materialize_dbf=True)
    assert all(
        getattr(module, attr).dtype == torch.float16
        and not getattr(module, attr).requires_grad
        and id(getattr(module, attr)) not in optimizer_parameter_ids
        for _name, module in modules
        for attr in ("scaling0", "scaling2", "scaling4")
    )

    state.resume_training()
    assert all(
        getattr(module, attr).dtype == torch.float32
        and getattr(module, attr).requires_grad
        and id(getattr(module, attr)) in optimizer_parameter_ids
        for _name, module in modules
        for attr in ("scaling0", "scaling2", "scaling4")
    )

    model(torch.randn(2, 16)).sum().backward()
    assert all(parameter.grad is not None for parameter in parameters)

    state.cleanup()
    assert all(
        getattr(module, attr).dtype == torch.float16 and not getattr(module, attr).requires_grad
        for _name, module in modules
        for attr in ("scaling0", "scaling2", "scaling4")
    )
