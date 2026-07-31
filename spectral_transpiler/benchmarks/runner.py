"""Benchmark runner for baseline and spectral compilation pipelines."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter

from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap

from spectral_transpiler.benchmarks.backends import (
    backend_snapshot,
    load_ibm_backend,
    load_runtime_service,
)
from spectral_transpiler.benchmarks.circuits import (
    draper_adder_benchmark,
    efficient_su2_benchmark,
    qaoa_ring_benchmark,
    qft_benchmark,
    random_benchmark_circuit,
    real_amplitudes_benchmark,
)
from spectral_transpiler.benchmarks.metrics import (
    BenchmarkResult,
    benchmark_result,
)
from spectral_transpiler.hardware.hardware_metric import HardwareMetric
from spectral_transpiler.pipeline.passes import (
    build_baseline_pass_manager,
    build_spectral_pass_manager,
)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Factory for a benchmark circuit."""

    name: str
    builder: Callable[[], QuantumCircuit]

    def build(self) -> QuantumCircuit:
        """Build the benchmark circuit."""
        return self.builder()


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    """Comparison between baseline and spectral compilation results."""

    name: str
    backend_name: str | None
    baseline: BenchmarkResult
    spectral: BenchmarkResult
    baseline_seconds: float
    spectral_seconds: float

    def to_dict(self) -> dict[str, object]:
        """Convert the comparison to a JSON-friendly dictionary."""
        return {
            "name": self.name,
            "backend_name": self.backend_name,
            "baseline_seconds": self.baseline_seconds,
            "spectral_seconds": self.spectral_seconds,
            "baseline": asdict(self.baseline),
            "spectral": asdict(self.spectral),
        }


def default_benchmark_cases() -> tuple[BenchmarkCase, ...]:
    """Return a small, representative benchmark suite."""
    return (
        BenchmarkCase(
            name="random-3q",
            builder=lambda: random_benchmark_circuit(3, 4, seed=123),
        ),
        BenchmarkCase(
            name="random-5q",
            builder=lambda: random_benchmark_circuit(5, 6, seed=321),
        ),
        BenchmarkCase(name="qft-3q", builder=lambda: qft_benchmark(3)),
        BenchmarkCase(name="qft-5q", builder=lambda: qft_benchmark(5)),
        BenchmarkCase(
            name="efficient-su2-3q",
            builder=lambda: efficient_su2_benchmark(3),
        ),
        BenchmarkCase(
            name="real-amplitudes-3q",
            builder=lambda: real_amplitudes_benchmark(3),
        ),
        BenchmarkCase(
            name="qaoa-ring-3q",
            builder=lambda: qaoa_ring_benchmark(3),
        ),
        BenchmarkCase(
            name="draper-adder-2q",
            builder=lambda: draper_adder_benchmark(2),
        ),
    )


def _bind_parameters(circuit: QuantumCircuit) -> QuantumCircuit:
    """Bind circuit parameters deterministically before benchmarking."""
    if not circuit.parameters:
        return circuit

    ordered_parameters = sorted(
        circuit.parameters, key=lambda parameter: parameter.name
    )
    assignments = {
        parameter: 0.1 + 0.2 * index
        for index, parameter in enumerate(ordered_parameters)
    }
    return circuit.assign_parameters(assignments, inplace=False)


def _run_pass_manager(
    pass_manager,
    circuit: QuantumCircuit,
) -> tuple[QuantumCircuit, float]:
    """Run a pass manager and measure the elapsed time."""
    start = perf_counter()
    compiled = pass_manager.run(circuit)
    return compiled, perf_counter() - start


def _backend_name(backend) -> str | None:
    """Return a stable backend name."""
    if backend is None:
        return None

    name = getattr(backend, "name", None)
    if callable(name):
        name = name()
    return name


def _run_prepared_case(
    case_name: str,
    circuit: QuantumCircuit,
    hardware_metric: HardwareMetric,
    *,
    backend=None,
) -> BenchmarkComparison:
    """Run a prepared circuit through both benchmark pipelines."""
    if backend is not None and circuit.num_qubits > backend.num_qubits:
        backend_name = _backend_name(backend)
        raise ValueError(
            f"Benchmark {case_name} requires {circuit.num_qubits} qubits, "
            f"but backend {backend_name} only has {backend.num_qubits}"
        )

    baseline_pass_manager = build_baseline_pass_manager(backend=backend)
    spectral_pass_manager = build_spectral_pass_manager(
        hardware_metric,
        backend=backend,
    )

    baseline_circuit, baseline_seconds = _run_pass_manager(
        baseline_pass_manager, circuit.copy()
    )
    spectral_circuit, spectral_seconds = _run_pass_manager(
        spectral_pass_manager, circuit.copy()
    )

    return BenchmarkComparison(
        name=case_name,
        backend_name=_backend_name(backend),
        baseline=benchmark_result(
            circuit,
            baseline_circuit,
            name=f"{case_name}-baseline",
            check_equivalence=backend is None,
        ),
        spectral=benchmark_result(
            circuit,
            spectral_circuit,
            name=f"{case_name}-spectral",
            check_equivalence=backend is None,
        ),
        baseline_seconds=baseline_seconds,
        spectral_seconds=spectral_seconds,
    )


def run_benchmark_case(
    case: BenchmarkCase,
    hardware_metric: HardwareMetric,
    *,
    backend=None,
) -> BenchmarkComparison:
    """Run one benchmark case through baseline and spectral pipelines."""
    circuit = _bind_parameters(case.build())
    return _run_prepared_case(
        case.name,
        circuit,
        hardware_metric,
        backend=backend,
    )


def run_benchmarks(
    cases: tuple[BenchmarkCase, ...] | None = None,
    *,
    hardware_metric: HardwareMetric,
    backend=None,
) -> list[BenchmarkComparison]:
    """Run a benchmark suite and skip cases that do not fit the backend."""
    results: list[BenchmarkComparison] = []
    for case in cases if cases is not None else default_benchmark_cases():
        circuit = _bind_parameters(case.build())
        if backend is not None and circuit.num_qubits > backend.num_qubits:
            continue
        results.append(
            _run_prepared_case(
                case.name,
                circuit,
                hardware_metric,
                backend=backend,
            )
        )
    return results


def run_benchmarks_with_ibm_backend(
    backend_name: str,
    cases: tuple[BenchmarkCase, ...] | None = None,
    *,
    channel: str = "ibm_quantum_platform",
    instance: str | None = None,
    token: str | None = None,
    service=None,
) -> list[BenchmarkComparison]:
    """Run the benchmark suite against a real IBM Runtime backend.

    Args:
        backend_name: Target IBM backend name, such as ``"ibm_fez"``.
        cases: Optional benchmark cases. Defaults to
            :func:`default_benchmark_cases`.
        channel: IBM Runtime channel name.
        instance: Optional IBM hub/group/project instance.
        token: Optional IBM API token.
        service: Optional pre-authenticated runtime service. When omitted,
            credentials are loaded using ``channel``/``instance``/``token``.

    Returns:
        Benchmark comparisons between baseline and spectral pipelines.
    """
    runtime_service = service or load_runtime_service(
        channel=channel,
        instance=instance,
        token=token,
    )
    backend = load_ibm_backend(backend_name, runtime_service)
    snapshot = backend_snapshot(backend)
    return run_benchmarks(
        cases=cases,
        hardware_metric=snapshot.hardware_metric,
        backend=backend,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build an argument parser for running benchmark reports as a script."""
    parser = argparse.ArgumentParser(
        description=(
            "Run spectral transpiler benchmarks and write a markdown report."
        )
    )
    parser.add_argument(
        "--backend-name",
        type=str,
        default=None,
        help="IBM Runtime backend name (for example: ibm_fez).",
    )
    parser.add_argument(
        "--channel",
        type=str,
        default="ibm_quantum_platform",
        help="IBM Runtime channel name.",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default=None,
        help="Optional IBM Runtime hub/group/project instance.",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional IBM Runtime API token.",
    )
    parser.add_argument(
        "--local-qubits",
        type=int,
        default=5,
        help=(
            "Qubit count for local synthetic topology when --backend-name "
            "is not provided."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark_results",
        help="Directory where the markdown benchmark report is saved.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional source label written in the report header.",
    )
    return parser


def _fit_cases_to_local_qubits(
    cases: tuple[BenchmarkCase, ...], local_qubits: int
) -> tuple[BenchmarkCase, ...]:
    """Keep only benchmark cases that fit in the local synthetic topology."""
    fitting_cases = []
    for case in cases:
        if case.build().num_qubits <= local_qubits:
            fitting_cases.append(case)
    return tuple(fitting_cases)


def main(argv: list[str] | None = None) -> int:
    """Run benchmarks from the command line and save a report."""
    from spectral_transpiler.benchmarks.reports import (
        run_and_save_benchmark_report,
    )

    args = _build_parser().parse_args(argv)

    backend = None
    cases = None
    if args.backend_name:
        service = load_runtime_service(
            channel=args.channel,
            instance=args.instance,
            token=args.token,
        )
        backend = load_ibm_backend(args.backend_name, service)
        hardware_metric = backend_snapshot(backend).hardware_metric
        source = args.source or "IBM Runtime"
    else:
        if args.local_qubits < 2:
            raise ValueError("--local-qubits must be at least 2.")
        coupling_map = CouplingMap.from_line(
            args.local_qubits, bidirectional=True
        )
        hardware_metric = HardwareMetric.from_coupling_map(coupling_map)
        source = args.source or "local-synthetic"
        cases = _fit_cases_to_local_qubits(
            default_benchmark_cases(), args.local_qubits
        )
        if not cases:
            raise ValueError(
                "No default benchmark cases fit within --local-qubits."
            )

    report_path = run_and_save_benchmark_report(
        output_dir=args.output_dir,
        source=source,
        hardware_metric=hardware_metric,
        backend=backend,
        cases=cases,
    )
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
