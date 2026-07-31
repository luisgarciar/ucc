"""Tests for benchmark generators and backend helpers."""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.providers.fake_provider import GenericBackendV2

from spectral_transpiler.benchmarks.backends import (
    backend_snapshot,
    hardware_metric_from_backend,
)
from spectral_transpiler.benchmarks.circuits import (
    draper_adder_benchmark,
    efficient_su2_benchmark,
    qaoa_ring_benchmark,
    qft_benchmark,
    random_benchmark_circuit,
    real_amplitudes_benchmark,
)
from spectral_transpiler.benchmarks.metrics import benchmark_result
from spectral_transpiler.benchmarks.runner import (
    BenchmarkCase,
    _fit_cases_to_local_qubits,
    main,
    run_benchmarks,
    run_benchmarks_with_ibm_backend,
)


def test_random_benchmark_circuit_returns_circuit():
    circuit = random_benchmark_circuit(4, 5, seed=123)
    assert circuit.num_qubits == 4
    assert circuit.depth() > 0


def test_qft_benchmark_width_matches_qubits():
    circuit = qft_benchmark(5)
    assert circuit.num_qubits == 5


def test_variational_benchmarks_width_match_qubits():
    assert efficient_su2_benchmark(6).num_qubits == 6
    assert real_amplitudes_benchmark(7).num_qubits == 7
    assert qaoa_ring_benchmark(5).num_qubits == 5


def test_draper_adder_benchmark_width_matches_qubits():
    circuit = draper_adder_benchmark(4)
    assert circuit.num_qubits >= 4


def test_backend_snapshot_uses_calibrated_target_weights():
    backend = GenericBackendV2(num_qubits=3)
    snapshot = backend_snapshot(backend)

    assert snapshot.backend_name == backend.name
    assert snapshot.num_qubits == 3
    assert len(snapshot.coupling_edges) > 0
    assert any(
        weight != 1.0
        for neighbors in snapshot.hardware_metric.adjacency.values()
        for weight in neighbors.values()
    )


def test_hardware_metric_from_backend_matches_snapshot_metric():
    backend = GenericBackendV2(num_qubits=3)
    snapshot = backend_snapshot(backend)
    metric = hardware_metric_from_backend(backend)

    assert metric.adjacency == snapshot.hardware_metric.adjacency


def test_benchmark_result_marks_equivalent_simple_circuits():
    original = QuantumCircuit(2)
    original.h(0)
    original.cx(0, 1)
    compiled = original.copy()

    result = benchmark_result(original, compiled, name="simple")

    assert result.name == "simple"
    assert result.equivalent


def test_benchmark_result_binds_parameters_deterministically():
    theta = Parameter("theta")

    original = QuantumCircuit(1)
    original.rx(theta, 0)
    compiled = original.copy()

    result = benchmark_result(original, compiled, name="parameterized")

    assert result.equivalent


def test_run_benchmarks_compares_baseline_and_spectral_pipelines():
    backend = GenericBackendV2(num_qubits=3)
    snapshot = backend_snapshot(backend)

    results = run_benchmarks(
        hardware_metric=snapshot.hardware_metric,
        backend=backend,
    )

    assert results
    assert all(result.backend_name == backend.name for result in results)
    assert all(result.baseline.depth_after >= 0 for result in results)
    assert all(result.spectral.depth_after >= 0 for result in results)


def test_run_benchmarks_with_ibm_backend_loads_backend_and_runs(monkeypatch):
    captured = {}
    service = object()
    backend = type("Backend", (), {"name": "ibm_fez", "num_qubits": 156})()
    metric = object()

    def fake_load_runtime_service(*, channel, instance, token):
        captured["runtime_kwargs"] = (channel, instance, token)
        return service

    def fake_load_ibm_backend(backend_name, runtime_service):
        captured["backend_lookup"] = (backend_name, runtime_service)
        return backend

    def fake_backend_snapshot(runtime_backend):
        captured["snapshot_backend"] = runtime_backend
        return type("Snapshot", (), {"hardware_metric": metric})()

    def fake_run_benchmarks(*, cases, hardware_metric, backend):
        captured["run_kwargs"] = (cases, hardware_metric, backend)
        return ["done"]

    monkeypatch.setattr(
        "spectral_transpiler.benchmarks.runner.load_runtime_service",
        fake_load_runtime_service,
    )
    monkeypatch.setattr(
        "spectral_transpiler.benchmarks.runner.load_ibm_backend",
        fake_load_ibm_backend,
    )
    monkeypatch.setattr(
        "spectral_transpiler.benchmarks.runner.backend_snapshot",
        fake_backend_snapshot,
    )
    monkeypatch.setattr(
        "spectral_transpiler.benchmarks.runner.run_benchmarks",
        fake_run_benchmarks,
    )

    result = run_benchmarks_with_ibm_backend(
        "ibm_fez",
        channel="ibm_quantum_platform",
        instance="hub/group/project",
        token="token",
    )

    assert result == ["done"]
    assert captured["runtime_kwargs"] == (
        "ibm_quantum_platform",
        "hub/group/project",
        "token",
    )
    assert captured["backend_lookup"] == ("ibm_fez", service)
    assert captured["snapshot_backend"] is backend
    assert captured["run_kwargs"] == (None, metric, backend)


def test_fit_cases_to_local_qubits_filters_larger_circuits():
    cases = (
        BenchmarkCase("small", lambda: QuantumCircuit(2)),
        BenchmarkCase("big", lambda: QuantumCircuit(5)),
    )

    filtered = _fit_cases_to_local_qubits(cases, 3)

    assert tuple(case.name for case in filtered) == ("small",)


def test_runner_main_local_mode_passes_filtered_cases(monkeypatch, tmp_path):
    captured = {}

    monkeypatch.setattr(
        "spectral_transpiler.benchmarks.runner.default_benchmark_cases",
        lambda: (
            BenchmarkCase("small", lambda: QuantumCircuit(2)),
            BenchmarkCase("big", lambda: QuantumCircuit(5)),
        ),
    )

    def fake_run_and_save_benchmark_report(**kwargs):
        captured.update(kwargs)
        path = tmp_path / "report.md"
        path.write_text("ok", encoding="utf-8")
        return path

    monkeypatch.setattr(
        "spectral_transpiler.benchmarks.reports.run_and_save_benchmark_report",
        fake_run_and_save_benchmark_report,
    )

    exit_code = main(
        [
            "--local-qubits",
            "3",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert tuple(case.name for case in captured["cases"]) == ("small",)
