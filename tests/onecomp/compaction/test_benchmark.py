"""The public compaction benchmark stays reproducible and body-safe."""

import importlib.util
import json
from pathlib import Path

_SCRIPT = Path(__file__).parents[3] / "benchmark" / "compaction" / "run_benchmark.py"


def _module():
    spec = importlib.util.spec_from_file_location("onecomp_compaction_benchmark", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_small_benchmark_proves_exact_recovery_and_writes_visuals(tmp_path):
    result = _module().run_benchmark(
        tmp_path,
        observations=8,
        body_chars=700,
        context_chars=3000,
        seed=17,
    )
    metrics = result["metrics"]
    assert metrics["exact_reconstruction_rate"] == 1.0
    assert metrics["checksum_verification_rate"] == 1.0
    assert metrics["needle_recovery_rate"] == 1.0
    assert metrics["catalog_completeness_rate"] == 1.0
    assert metrics["retry_idempotent"] is True
    assert metrics["provider_guard_coverage"] == 1.0
    assert metrics["indexed_body_search_exact"] is True
    assert metrics["chunk_recall_latency_ms_p95"] >= 0
    assert metrics["sequential_chunk_reconstruction_exact"] is True
    assert metrics["sequential_chunk_reconstruction_ms"] >= 0
    assert metrics["compression_ratio"] < 1.0
    assert result["corpus"]["keep_recent"] == 0
    report_text = (tmp_path / "run-report.json").read_text(encoding="utf-8")
    assert "VERIFY-17" not in report_text
    assert all(Path(path).is_file() for path in result["artifacts"]["dashboards"])
    json.dumps(result)


def test_a_real_corpus_replaces_the_generated_trajectory(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "logs").mkdir(parents=True)
    lines = [
        f"2005-12-04 04:{n % 60:02d}:44 [error] child {n} in error state 6" for n in range(400)
    ]
    (corpus / "logs" / "apache.log").write_bytes("\r\n".join(lines).encode("utf-8"))
    (corpus / "build.txt").write_text("compiling módulo λ\n" * 300 + "BUILD FAILED\n", "utf-8")
    (corpus / "empty.txt").write_text("", "utf-8")

    result = _module().run_benchmark(
        tmp_path / "run",
        observations=99,
        body_chars=99,
        context_chars=3000,
        seed=5,
        corpus=corpus,
    )

    metrics = result["metrics"]
    assert result["corpus"]["files"] == ["build.txt", "logs/apache.log"]
    assert result["corpus"]["observations"] == 2
    assert result["corpus"]["public_generated_data"] is False
    assert metrics["exact_reconstruction_rate"] == 1.0
    assert metrics["needle_recovery_rate"] == 1.0
    assert metrics["indexed_body_search_exact"] is True
    assert metrics["retry_idempotent"] is True
    assert metrics["compression_ratio"] < 1.0
    report_text = (tmp_path / "run" / "run-report.json").read_text(encoding="utf-8")
    assert "in error state" not in report_text and "BUILD FAILED" not in report_text


def test_a_corpus_file_of_short_lines_is_found_by_one_of_its_lines(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.log").write_text("build step ok\n" * 400, "utf-8")
    (corpus / "blank.txt").write_text(" \n\n", "utf-8")
    (corpus / "z-ids.txt").write_text("".join(f"{n}\n" for n in range(2000)), "utf-8")

    result = _module().run_benchmark(
        tmp_path / "run",
        observations=9,
        body_chars=9,
        context_chars=3000,
        seed=1,
        corpus=corpus,
    )

    assert result["corpus"]["files"] == ["a.log", "z-ids.txt"]
    assert result["metrics"]["indexed_body_search_exact"] is True
    assert result["metrics"]["needle_recovery_rate"] == 1.0
