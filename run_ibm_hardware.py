"""Run the existing 18-qubit MBQC Grover circuit on an IBM Quantum QPU.

This file intentionally keeps hardware execution separate from MBQC_Grover.py:

    MBQC_Grover.py       -> circuit construction and ideal Aer verification
    run_ibm_hardware.py  -> IBM backend selection, transpilation, submission,
                            result retrieval, and hardware-result export

The IBM Quantum credential must already have been saved locally with
QiskitRuntimeService.save_account(). Never place an API key in this file.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt
import qiskit
import qiskit_ibm_runtime
from qiskit.result import marginal_counts
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


# ---------------------------------------------------------------------------
# Block 1: Locate and import the already verified MBQC Grover circuit builder.
# ---------------------------------------------------------------------------

try:
    from MBQC_Grover import build_mbqc_grover
except ModuleNotFoundError:
    # This fallback lets the script run from the Codex workspace. If the file
    # is placed beside MBQC_Grover.py, the normal import above is used instead.
    PROJECT_DIR = Path(
        r"C:\Users\2603087\Documents\04. Repo\two-qubit-grover"
    )
    if not (PROJECT_DIR / "MBQC_Grover.py").exists():
        raise RuntimeError(
            "MBQC_Grover.py was not found. Put this script beside it or "
            "update PROJECT_DIR."
        )
    sys.path.insert(0, str(PROJECT_DIR))
    from MBQC_Grover import build_mbqc_grover  # type: ignore[no-redef]


N_QUBITS = 18
OUTPUT_BITS = (16, 17)
OUTCOMES = ("00", "01", "10", "11")


# ---------------------------------------------------------------------------
# Block 2: Define command-line options.
#
# Examples:
#   python run_ibm_hardware.py --oracle 00 --shots 128
#   python run_ibm_hardware.py --oracle 11 --shots 256 --backend ibm_fez
#   python run_ibm_hardware.py --oracle 00 --initial-layout 0,1,2,...,17
# ---------------------------------------------------------------------------

def parse_initial_layout(value: str) -> list[int]:
    """Parse 18 comma-separated physical qubit indices."""

    try:
        layout = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--initial-layout must contain comma-separated integers"
        ) from exc

    if len(layout) != N_QUBITS:
        raise argparse.ArgumentTypeError(
            f"--initial-layout requires exactly {N_QUBITS} physical qubit indices"
        )
    if any(index < 0 for index in layout):
        raise argparse.ArgumentTypeError(
            "--initial-layout indices must be non-negative"
        )
    if len(set(layout)) != len(layout):
        raise argparse.ArgumentTypeError(
            "--initial-layout cannot contain duplicate physical qubits"
        )
    return layout


def parse_args() -> argparse.Namespace:
    """Parse the oracle, shot count, backend, and transpiler settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the paper's 18-qubit MBQC Grover pattern on IBM Quantum "
            "hardware."
        )
    )
    parser.add_argument(
        "--oracle",
        choices=OUTCOMES,
        default="00",
        help="Two-bit state marked by the Grover oracle (default: 00).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=128,
        help="Number of QPU shots (default: 128).",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help=(
            "IBM backend name, for example ibm_fez. If omitted, select the "
            "least-busy operational backend that supports dynamic circuits."
        ),
    )
    parser.add_argument(
        "--optimization-level",
        type=int,
        choices=(0, 1, 2, 3),
        default=1,
        help="Qiskit transpiler optimization level (default: 1).",
    )
    parser.add_argument(
        "--seed-transpiler",
        type=int,
        default=20250723,
        help="Seed used for reproducible hardware mapping (default: 20250723).",
    )
    parser.add_argument(
        "--initial-layout",
        type=parse_initial_layout,
        default=None,
        help=(
            "Optional comma-separated physical qubits for logical q0...q17. "
            "If omitted, the transpiler chooses the initial layout."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "ibm_hardware_results",
        help="Directory for JSON and PNG results.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Block 3: Connect to IBM Quantum and choose a compatible backend.
#
# use_fractional_gates=False is deliberate: IBM control-flow circuits require
# a backend target that exposes dynamic-control instructions.
# ---------------------------------------------------------------------------

def select_backend(
    service: QiskitRuntimeService,
    backend_name: str | None,
):
    """Return an explicit backend or the least-busy dynamic-circuit backend."""

    if backend_name:
        backend = service.backend(
            backend_name,
            use_fractional_gates=False,
        )
    else:
        backend = service.least_busy(
            min_num_qubits=N_QUBITS,
            operational=True,
            simulator=False,
            dynamic_circuits=True,
            use_fractional_gates=False,
        )

    if backend.num_qubits < N_QUBITS:
        raise RuntimeError(
            f"{backend.name} has only {backend.num_qubits} qubits; "
            f"this experiment requires {N_QUBITS}."
        )

    return backend


# ---------------------------------------------------------------------------
# Block 4: Convert the logical circuit into an ISA circuit for the chosen QPU.
#
# The original logical circuit must not be submitted directly. The pass manager
# maps its qubits and gates to the backend's topology and native instruction set.
# ---------------------------------------------------------------------------

def transpile_for_backend(
    circuit,
    backend,
    optimization_level: int,
    seed_transpiler: int,
    initial_layout: list[int] | None,
):
    """Transpile the dynamic MBQC circuit against the backend target."""

    pass_manager = generate_preset_pass_manager(
        target=backend.target,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        initial_layout=initial_layout,
    )
    return pass_manager.run(circuit)


def circuit_layout_metadata(isa_circuit) -> dict[str, Any]:
    """Describe the transpiler's initial, final, and actually used qubits."""

    layout = isa_circuit.layout
    if layout is None:
        return {
            "transpiler_initial_logical_to_physical": None,
            "final_logical_to_physical": None,
            "physical_qubits_touched": [],
        }

    initial_indices = layout.initial_index_layout(filter_ancillas=True)
    final_indices = layout.final_index_layout(filter_ancillas=True)

    initial_mapping = {
        f"q{logical}": int(physical)
        for logical, physical in enumerate(initial_indices[:N_QUBITS])
    }
    final_mapping = {
        f"q{logical}": int(physical)
        for logical, physical in enumerate(final_indices[:N_QUBITS])
    }

    touched = sorted(
        {
            isa_circuit.find_bit(qubit).index
            for instruction in isa_circuit.data
            for qubit in instruction.qubits
        }
    )

    return {
        "transpiler_initial_logical_to_physical": initial_mapping,
        "final_logical_to_physical": final_mapping,
        "physical_qubits_touched": touched,
    }


# ---------------------------------------------------------------------------
# Block 5: Extract counts from a SamplerV2 result.
#
# The circuit's classical register is named "c", so the usual result location
# is result[0].data.c. The fallback makes failures easier to diagnose if a
# future Qiskit version returns a different register name.
# ---------------------------------------------------------------------------

def sampler_counts(runtime_result) -> dict[str, int]:
    """Extract an ordinary counts dictionary from a SamplerV2 result."""

    data = runtime_result[0].data
    if hasattr(data, "c") and hasattr(data.c, "get_counts"):
        return dict(data.c.get_counts())

    for field_name in data.keys():
        field = getattr(data, field_name)
        if hasattr(field, "get_counts"):
            return dict(field.get_counts())

    raise RuntimeError(
        "Sampler result contains no classical BitArray with get_counts()."
    )


# ---------------------------------------------------------------------------
# Block 6: Reduce the 18-bit transcript to the two logical output bits.
#
# Qiskit displays classical bits from high to low, so marginalizing c16 and c17
# yields the expected Grover order c17 c16, matching oracle strings such as 01.
# ---------------------------------------------------------------------------

def logical_output_counts(full_counts: dict[str, int]) -> dict[str, int]:
    """Return stable two-bit counts for logical outputs c17 c16."""

    marginal = marginal_counts(full_counts, indices=list(OUTPUT_BITS))
    return {outcome: int(marginal.get(outcome, 0)) for outcome in OUTCOMES}


# ---------------------------------------------------------------------------
# Block 7: Save machine-readable metadata before and after execution.
#
# The pending file is written immediately after submission, so the job ID is
# preserved even if the terminal closes while the QPU job is queued.
# ---------------------------------------------------------------------------

def json_safe(value: Any) -> Any:
    """Convert IBM/Qiskit metadata into values accepted by json.dumps."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): json_safe(child) for key, child in value.items()}
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [json_safe(child) for child in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    return str(value)


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write UTF-8 JSON with readable indentation."""

    path.write_text(
        json.dumps(json_safe(value), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def plot_output_counts(
    counts: dict[str, int],
    oracle: str,
    backend_name: str,
    output_path: Path,
) -> None:
    """Save a compact bar chart of the two logical output bits."""

    values = [counts[outcome] for outcome in OUTCOMES]
    colors = ["#24764f" if state == oracle else "#9fb4c3" for state in OUTCOMES]

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    bars = axis.bar(OUTCOMES, values, color=colors)
    axis.set_title(
        f"IBM QPU MBQC Grover: oracle {oracle}\nbackend {backend_name}"
    )
    axis.set_xlabel("Logical output c17 c16")
    axis.set_ylabel("Count")
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.bar_label(bars, padding=3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# Block 8: Main hardware workflow.
#
# Build -> select backend -> transpile -> submit -> save job ID -> wait for
# result -> marginalize output -> calculate success probability -> export.
# ---------------------------------------------------------------------------

def main() -> None:
    """Submit one MBQC Grover experiment and export its hardware results."""

    args = parse_args()
    client_started_at = datetime.now().astimezone()
    client_started_counter = perf_counter()
    if args.shots <= 0:
        raise ValueError("--shots must be a positive integer")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading saved IBM Quantum credentials...")
    service = QiskitRuntimeService()

    print("[2/6] Selecting a dynamic-circuit backend...")
    backend = select_backend(service, args.backend)
    if args.initial_layout and max(args.initial_layout) >= backend.num_qubits:
        raise ValueError(
            "--initial-layout contains a physical qubit index outside "
            f"{backend.name}, which has indices 0...{backend.num_qubits - 1}"
        )
    status = backend.status()
    print(
        f"      backend={backend.name}, qubits={backend.num_qubits}, "
        f"pending_jobs={status.pending_jobs}"
    )

    print(
        f"[3/6] Building MBQC Grover circuit "
        f"(oracle={args.oracle}, shots={args.shots})..."
    )
    logical_circuit = build_mbqc_grover(args.oracle)

    print("[4/6] Transpiling for the selected QPU...")
    transpile_started = perf_counter()
    isa_circuit = transpile_for_backend(
        logical_circuit,
        backend,
        optimization_level=args.optimization_level,
        seed_transpiler=args.seed_transpiler,
        initial_layout=args.initial_layout,
    )
    transpilation_seconds = perf_counter() - transpile_started
    layout_metadata = circuit_layout_metadata(isa_circuit)
    operation_counts = {
        str(name): int(count)
        for name, count in isa_circuit.count_ops().items()
    }
    print(
        f"      logical_depth={logical_circuit.depth()}, "
        f"isa_depth={isa_circuit.depth()}"
    )

    print("[5/6] Submitting to IBM Quantum SamplerV2...")
    sampler = SamplerV2(mode=backend)
    submit_started = perf_counter()
    job = sampler.run([isa_circuit], shots=args.shots)
    submission_api_seconds = perf_counter() - submit_started
    job_id = job.job_id()
    print(f"      job_id={job_id}")
    print("      The job may remain queued. The job ID has been saved locally.")

    submitted_at = datetime.now().astimezone()
    pending_path = args.output_dir / f"IBM_{job_id}_pending.json"
    common_metadata: dict[str, Any] = {
        "software_versions": {
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "client_started_at": client_started_at.isoformat(timespec="seconds"),
        "submitted_at": submitted_at.isoformat(timespec="seconds"),
        "job_id": job_id,
        "backend": backend.name,
        "oracle": args.oracle,
        "requested_shots": args.shots,
        "optimization_level": args.optimization_level,
        "seed_transpiler": args.seed_transpiler,
        "requested_initial_layout": args.initial_layout,
        **layout_metadata,
        "logical_qubits": logical_circuit.num_qubits,
        "logical_depth": logical_circuit.depth(),
        "isa_depth": isa_circuit.depth(),
        "isa_operation_counts": operation_counts,
        "timing": {
            "transpilation_seconds": transpilation_seconds,
            "submission_api_seconds": submission_api_seconds,
            "wait_for_result_seconds": None,
            "client_total_wall_seconds": None,
            "ibm_reported_usage_seconds": None,
            "ibm_job_metrics": None,
        },
    }
    write_json(
        pending_path,
        {**common_metadata, "status": "submitted"},
    )

    wait_started = perf_counter()
    try:
        runtime_result = job.result()
    except KeyboardInterrupt:
        print("\nWaiting interrupted; the IBM job was not cancelled.")
        print(f"Retrieve it later from the IBM dashboard with job ID: {job_id}")
        print(f"Submission metadata: {pending_path}")
        return
    wait_for_result_seconds = perf_counter() - wait_started

    print("[6/6] Processing and exporting QPU results...")
    completed_at = datetime.now().astimezone()
    client_total_wall_seconds = perf_counter() - client_started_counter
    try:
        ibm_metrics = job.metrics()
    except Exception:
        ibm_metrics = None
    try:
        ibm_usage_seconds = job.usage()
    except Exception:
        ibm_usage_seconds = None

    full_counts = sampler_counts(runtime_result)
    output_counts = logical_output_counts(full_counts)
    total_shots = sum(output_counts.values())
    success_count = output_counts[args.oracle]
    success_probability = success_count / total_shots if total_shots else 0.0

    result_path = args.output_dir / f"IBM_{job_id}_result.json"
    plot_path = args.output_dir / f"IBM_{job_id}_output.png"

    write_json(
        result_path,
        {
            **common_metadata,
            "status": "completed",
            "completed_at": completed_at.isoformat(timespec="seconds"),
            "timing": {
                "transpilation_seconds": transpilation_seconds,
                "submission_api_seconds": submission_api_seconds,
                "wait_for_result_seconds": wait_for_result_seconds,
                "client_total_wall_seconds": client_total_wall_seconds,
                "ibm_reported_usage_seconds": ibm_usage_seconds,
                "ibm_job_metrics": ibm_metrics,
            },
            "actual_shots": total_shots,
            "logical_output_order": "c17 c16",
            "logical_output_counts": output_counts,
            "target_success_count": success_count,
            "target_success_probability": success_probability,
            "full_18_bit_counts": full_counts,
        },
    )
    plot_output_counts(
        output_counts,
        oracle=args.oracle,
        backend_name=backend.name,
        output_path=plot_path,
    )

    print("")
    print("IBM Quantum experiment completed")
    print(f"  backend:             {backend.name}")
    print(f"  job ID:              {job_id}")
    print(f"  oracle:              {args.oracle}")
    print(f"  logical counts:      {output_counts}")
    print(f"  success probability: {success_probability:.4f}")
    print(f"  result JSON:         {result_path}")
    print(f"  result plot:         {plot_path}")


if __name__ == "__main__":
    main()
