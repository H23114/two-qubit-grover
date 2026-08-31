"""Inspect two completed IBM Runtime jobs and build a hardware-noise profile.

This is a read-only analysis:

* It retrieves existing jobs with ``service.job(job_id)``.
* It does not submit a circuit or consume new QPU shots.
* It queries the calibration snapshot nearest each job's creation time.

Run the whole file:

    python noise_profile_lab.py

Or open it in VS Code and execute one ``# %%`` cell at a time.
"""

from __future__ import annotations

# %% 1. Imports and experiment definitions

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import qiskit
import qiskit_ibm_runtime
from qiskit import QuantumCircuit
from qiskit_ibm_runtime import QiskitRuntimeService


@dataclass(frozen=True)
class Experiment:
    """Minimal information needed to retrieve one completed Runtime job."""

    label: str
    job_id: str
    backend_name: str
    expected_physical_qubits: tuple[int, ...]


EXPERIMENTS = (
    Experiment(
        label="job_1",
        job_id="d9gt864honhs73ac7o6g",
        backend_name="ibm_fez",
        expected_physical_qubits=(
            109,
            110,
            111,
            112,
            118,
            123,
            124,
            125,
            127,
            128,
            129,
            136,
            137,
            143,
            144,
            145,
            146,
            147,
        ),
    ),
    Experiment(
        label="job_2",
        job_id="d9hhk350k0jc738i703g",
        backend_name="ibm_marrakesh",
        expected_physical_qubits=(
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            19,
            35,
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read existing IBM Runtime jobs and export historical noise data."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "noise_analysis",
        help="Directory for the generated CSV and JSON files.",
    )
    return parser.parse_args()


# %% 2. Connect to IBM Quantum and retrieve an old job

def extract_submitted_circuit(job) -> QuantumCircuit:
    """Return the exact ISA circuit retained in a SamplerV2 job input."""

    inputs = job.inputs
    pubs = inputs.get("pubs") if isinstance(inputs, dict) else None
    if not pubs:
        raise RuntimeError(
            f"Job {job.job_id()} does not expose submitted pubs."
        )

    first_pub = pubs[0]
    if hasattr(first_pub, "circuit"):
        circuit = first_pub.circuit
    elif isinstance(first_pub, (list, tuple)) and first_pub:
        circuit = first_pub[0]
    else:
        raise RuntimeError(
            f"Cannot find a circuit in job {job.job_id()} inputs."
        )

    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"Unexpected circuit type in job {job.job_id()}: "
            f"{type(circuit).__name__}"
        )
    return circuit


def circuit_resources(circuit: QuantumCircuit) -> tuple[list[int], Counter]:
    """Extract physical qubits and exact directed CZ edges from an ISA circuit."""

    physical_qubits: set[int] = set()
    cz_edges: Counter[tuple[int, int]] = Counter()

    for instruction in circuit.data:
        indices = tuple(
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        )
        physical_qubits.update(indices)
        if instruction.operation.name == "cz" and len(indices) == 2:
            cz_edges[(indices[0], indices[1])] += 1

    return sorted(physical_qubits), cz_edges


def layout_rows(
    experiment: Experiment,
    circuit: QuantumCircuit,
) -> list[dict[str, Any]]:
    """Recover initial and post-routing logical-to-physical mappings."""

    if circuit.layout is None:
        return []

    initial = circuit.layout.initial_index_layout(
        filter_ancillas=True
    )[:18]
    final = circuit.layout.final_index_layout(filter_ancillas=True)[:18]

    return [
        {
            "job_label": experiment.label,
            "job_id": experiment.job_id,
            "backend": experiment.backend_name,
            "logical_qubit": f"q{logical}",
            "initial_physical_qubit": int(initial[logical]),
            "final_physical_qubit": int(final[logical]),
            "changed_by_routing": initial[logical] != final[logical],
            "evidence": "job.inputs submitted ISA circuit layout",
        }
        for logical in range(min(len(initial), len(final)))
    ]


# %% 3. Read one calibration value at a time

def safe_value(call: Callable[[], Any]) -> Any:
    """Return None when a calibration field is unavailable."""

    try:
        return call()
    except (KeyError, TypeError, ValueError):
        return None


def base_row(
    experiment: Experiment,
    job_created_at: datetime,
    calibration_time: Any,
    category: str,
    resource_type: str,
    resource: str,
    metric: str,
    value: Any,
    unit: str,
    evidence: str,
    interpretation: str,
    possible_mitigation: str,
) -> dict[str, Any]:
    return {
        "job_label": experiment.label,
        "job_id": experiment.job_id,
        "backend": experiment.backend_name,
        "job_created_at": job_created_at.isoformat(),
        "calibration_time": str(calibration_time),
        "category": category,
        "resource_type": resource_type,
        "resource": resource,
        "metric": metric,
        "value": value,
        "unit": unit,
        "evidence": evidence,
        "interpretation": interpretation,
        "possible_mitigation": possible_mitigation,
    }


def qubit_noise_rows(
    experiment: Experiment,
    job_created_at: datetime,
    calibration_time: Any,
    properties,
    physical_qubit: int,
) -> list[dict[str, Any]]:
    """Collect decoherence, readout, and SX calibration for one qubit."""

    resource = f"q{physical_qubit}"
    evidence = "backend.properties(datetime=job.creation_date)"
    definitions = (
        (
            "decoherence",
            "T1",
            safe_value(lambda: properties.t1(physical_qubit) * 1e6),
            "us",
            "Energy-relaxation timescale; larger is generally better.",
            "Prefer longer-T1 qubits and reduce scheduled circuit duration.",
        ),
        (
            "decoherence",
            "T2",
            safe_value(lambda: properties.t2(physical_qubit) * 1e6),
            "us",
            "Phase-coherence timescale; larger is generally better.",
            "Prefer longer-T2 qubits; reduce idle time or evaluate DD.",
        ),
        (
            "SPAM/readout",
            "readout_error",
            safe_value(lambda: properties.readout_error(physical_qubit)),
            "probability",
            "Estimated probability of an incorrect readout.",
            "Use readout-error mitigation or a lower-error output layout.",
        ),
        (
            "mid-circuit measurement/feed-forward",
            "measurement_duration",
            safe_value(lambda: properties.readout_length(physical_qubit) * 1e6),
            "us",
            "Measurement occupies time while other qubits can decohere.",
            "Reduce adaptive rounds or choose faster-measurement qubits/backend.",
        ),
        (
            "single-qubit gate",
            "sx_error",
            safe_value(
                lambda: properties.gate_error("sx", [physical_qubit])
            ),
            "probability",
            "Estimated SX gate error on this physical qubit.",
            "Use error-aware layout and reduce unnecessary one-qubit pulses.",
        ),
        (
            "single-qubit gate",
            "sx_duration",
            safe_value(
                lambda: properties.gate_length("sx", [physical_qubit]) * 1e9
            ),
            "ns",
            "Calibrated SX pulse duration.",
            "Prefer shorter calibrated operations when other errors are similar.",
        ),
    )

    return [
        base_row(
            experiment,
            job_created_at,
            calibration_time,
            category,
            "qubit",
            resource,
            metric,
            value,
            unit,
            evidence,
            interpretation,
            mitigation,
        )
        for (
            category,
            metric,
            value,
            unit,
            interpretation,
            mitigation,
        ) in definitions
    ]


def cz_noise_rows(
    experiment: Experiment,
    job_created_at: datetime,
    calibration_time: Any,
    properties,
    edge: tuple[int, int],
    count: int,
) -> list[dict[str, Any]]:
    """Collect error and duration for one CZ edge used by the ISA circuit."""

    q0, q1 = edge
    resource = f"q{q0}-q{q1}"
    circuit_evidence = "job.inputs submitted ISA circuit"
    calibration_evidence = (
        "job.inputs ISA edge + "
        "backend.properties(datetime=job.creation_date)"
    )

    return [
        base_row(
            experiment,
            job_created_at,
            calibration_time,
            "CZ/routing",
            "directed_cz_edge",
            resource,
            "cz_count",
            count,
            "count",
            circuit_evidence,
            "Number of CZ instructions executed on this directed edge.",
            "Reduce routing and repeated entangling operations.",
        ),
        base_row(
            experiment,
            job_created_at,
            calibration_time,
            "CZ/routing",
            "directed_cz_edge",
            resource,
            "cz_error",
            safe_value(lambda: properties.gate_error("cz", [q0, q1])),
            "probability",
            calibration_evidence,
            "Estimated CZ error for the exact physical edge.",
            "Use an error-aware layout and avoid high-error CZ edges.",
        ),
        base_row(
            experiment,
            job_created_at,
            calibration_time,
            "CZ/routing",
            "directed_cz_edge",
            resource,
            "cz_duration",
            safe_value(
                lambda: properties.gate_length("cz", [q0, q1]) * 1e9
            ),
            "ns",
            calibration_evidence,
            "Longer CZ duration increases exposure to decoherence.",
            "Prefer shorter CZ edges and reduce the transpiled CZ count.",
        ),
    ]


# %% 4. Distinguish unavailable metrics from measured evidence

def unavailable_rows(
    experiment: Experiment,
    job_created_at: datetime,
    calibration_time: Any,
) -> list[dict[str, Any]]:
    """Record important noise classes not exposed by BackendProperties."""

    return [
        base_row(
            experiment,
            job_created_at,
            calibration_time,
            "mid-circuit measurement/feed-forward",
            "backend",
            experiment.backend_name,
            "feed_forward_error_or_latency",
            None,
            "not_available",
            "not exposed as a standard BackendProperties metric",
            "This experiment cannot isolate feed-forward error from other noise.",
            "Use a dedicated dynamic-circuit latency/benchmark experiment.",
        ),
        base_row(
            experiment,
            job_created_at,
            calibration_time,
            "crosstalk",
            "backend",
            experiment.backend_name,
            "crosstalk_error",
            None,
            "not_available",
            "not exposed as a standard BackendProperties metric",
            "Per-gate calibration does not prove absence of simultaneous crosstalk.",
            "Run simultaneous RB or a dedicated spectator-qubit experiment.",
        ),
    ]


# %% 5. Export CSV/JSON files

def parse_ibm_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def seconds_between(start: str | None, end: str | None) -> float | None:
    start_time = parse_ibm_time(start)
    end_time = parse_ibm_time(end)
    if start_time is None or end_time is None:
        return None
    return (end_time - start_time).total_seconds()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(child) for child in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    return str(value)


def analyze_experiment(
    service: QiskitRuntimeService,
    experiment: Experiment,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    print(f"\n[{experiment.label}] Retrieving {experiment.job_id}...")
    job = service.job(experiment.job_id)
    circuit = extract_submitted_circuit(job)
    physical_qubits, cz_edges = circuit_resources(circuit)

    expected = sorted(experiment.expected_physical_qubits)
    if physical_qubits != expected:
        raise RuntimeError(
            f"{experiment.label} physical-qubit mismatch.\n"
            f"Expected: {expected}\n"
            f"ISA job:  {physical_qubits}"
        )

    backend = service.backend(
        experiment.backend_name,
        use_fractional_gates=False,
    )
    properties = backend.properties(datetime=job.creation_date)
    if properties is None:
        raise RuntimeError(
            f"No historical properties returned for {experiment.backend_name}."
        )

    properties_dict = properties.to_dict()
    calibration_time = properties_dict.get("last_update_date")

    print(f"  backend:      {experiment.backend_name}")
    print(f"  created:      {job.creation_date.isoformat()}")
    print(f"  calibration:  {calibration_time}")
    print(f"  physical q:   {physical_qubits}")
    print(f"  unique CZ:    {len(cz_edges)}")

    noise_rows: list[dict[str, Any]] = []
    for physical_qubit in physical_qubits:
        noise_rows.extend(
            qubit_noise_rows(
                experiment,
                job.creation_date,
                calibration_time,
                properties,
                physical_qubit,
            )
        )
    for edge, count in sorted(cz_edges.items()):
        noise_rows.extend(
            cz_noise_rows(
                experiment,
                job.creation_date,
                calibration_time,
                properties,
                edge,
                count,
            )
        )
    noise_rows.extend(
        unavailable_rows(
            experiment,
            job.creation_date,
            calibration_time,
        )
    )

    metrics = job.metrics()
    timestamps = metrics.get("timestamps", {})
    summary = {
        "job_label": experiment.label,
        "job_id": experiment.job_id,
        "backend": experiment.backend_name,
        "status": str(job.status()),
        "job_created_at": job.creation_date.isoformat(),
        "calibration_time": str(calibration_time),
        "qiskit_local_version": qiskit.__version__,
        "qiskit_ibm_runtime_local_version": qiskit_ibm_runtime.__version__,
        "qiskit_job_reported_versions": metrics.get("qiskit_version"),
        "physical_qubits": physical_qubits,
        "unique_directed_cz_edges": len(cz_edges),
        "total_cz_count": sum(cz_edges.values()),
        "queue_seconds": seconds_between(
            timestamps.get("created"),
            timestamps.get("running"),
        ),
        "runtime_window_seconds": seconds_between(
            timestamps.get("running"),
            timestamps.get("finished"),
        ),
        "circuits_execution_seconds": (
            metrics.get("circuits_execution_time_ns", 0) / 1e9
            if metrics.get("circuits_execution_time_ns") is not None
            else None
        ),
        "qpu_charge_time_seconds": metrics.get("usage", {}).get(
            "qpu_charge_time_seconds"
        ),
        "raw_job_metrics": metrics,
        "exact_resource_evidence": "job.inputs submitted ISA circuit",
    }

    return noise_rows, layout_rows(experiment, circuit), summary


# %% 6. Run both completed jobs; no new hardware job is submitted

def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Connecting with the IBM Quantum account saved on this computer...")
    service = QiskitRuntimeService()

    all_noise_rows: list[dict[str, Any]] = []
    all_layout_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for experiment in EXPERIMENTS:
        noise_rows, mapping_rows, summary = analyze_experiment(
            service,
            experiment,
        )
        all_noise_rows.extend(noise_rows)
        all_layout_rows.extend(mapping_rows)
        summaries.append(summary)

    noise_path = args.output_dir / "noise_profile.csv"
    layout_path = args.output_dir / "layout_mapping.csv"
    summary_csv_path = args.output_dir / "job_summary.csv"
    summary_json_path = args.output_dir / "job_summary.json"

    write_csv(noise_path, all_noise_rows)
    write_csv(layout_path, all_layout_rows)
    write_csv(
        summary_csv_path,
        [
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, dict))
                else value
                for key, value in summary.items()
                if key != "raw_job_metrics"
            }
            for summary in summaries
        ],
    )
    summary_json_path.write_text(
        json.dumps(json_safe(summaries), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nAnalysis complete. No QPU job was submitted.")
    print(f"  noise profile: {noise_path}")
    print(f"  layout mapping: {layout_path}")
    print(f"  job timing CSV: {summary_csv_path}")
    print(f"  full metadata:  {summary_json_path}")


if __name__ == "__main__":
    main()
