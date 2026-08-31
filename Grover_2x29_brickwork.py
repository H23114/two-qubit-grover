#!/usr/bin/env python3
"""Standalone Qiskit validation of a 2x29 BFK09 Brickwork Grover pattern.

The public graph contains 58 vertices arranged as two rows and 29 columns.
Columns 1--28 are measured in the XY plane; column 29 contains the two
logical outputs.  This file implements the O_00 two-qubit Grover pattern from
the supplied diagram, including:

* complete graph-state preparation (H on every vertex, then all CZ edges),
* the supplied base measurement angles,
* east-flow adaptive feed-forward,
* final output Pauli-frame corrections,
* Z-basis readout of the two output qubits, and
* an ideal Qiskit Statevector correctness check.

Qubit and bit conventions
-------------------------
``q(row, col) = 2*col + row``.  Thus q0/q1 are the first column and
q56/q57 are the output column.  Human-readable strings are always printed in
top-to-bottom order ``q0q1``.  This differs from Qiskit's usual little-endian
count-key display, which would show the same two bits as ``q1q0``.

Why the ideal checker uses four resident qubits
------------------------------------------------
A dense 58-qubit statevector requires 2**58 complex amplitudes.  The script
therefore constructs the full 58-qubit dynamic circuit for inspection, but
validates it with an equivalent just-in-time graph-state execution: only the
current and next Brickwork columns are resident (four Qiskit qubits).  CZ
gates commute, and the eastward flow only depends on already measured
columns, so this streaming execution is exactly the same MBQC pattern; it is
not a smaller graph.

Requirements: Python 3.10+, NumPy, Qiskit 2.x.  Qiskit Aer is not required.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector


ROWS = 2
COLS = 29
MEASURED_COLS = COLS - 1
N_VERTICES = ROWS * COLS

# BFK09 Definition-1 rung positions, expressed in the diagram's 1-based
# column convention.  The final rung joins the two output vertices.
VERTICAL_COLUMNS_1_BASED = (3, 5, 11, 13, 19, 21, 27, 29)
VERTICAL_COLUMNS = frozenset(col - 1 for col in VERTICAL_COLUMNS_1_BASED)

# O_00 base angles from the supplied 2x29 diagram.  Values are multiples of
# pi/4.  Each pair is one 2x5 Brickwork cell: four measured columns plus the
# shared boundary column.  Seven cells therefore occupy 1 + 7*4 = 29 columns.
ZERO_CELL = (0, 0, 0, 0)
ANGLE_CELLS_O00: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...] = (
    ((0, 0, -2, 4), (4, -2, -2, -2)),
    (ZERO_CELL, ZERO_CELL),
    ((2, 2, 0, 0), (4, -2, -2, 2)),
    (ZERO_CELL, ZERO_CELL),
    ((2, 2, 2, 0), ZERO_CELL),
    (ZERO_CELL, ZERO_CELL),
    (ZERO_CELL, ZERO_CELL),
)

Vertex = Tuple[int, int]  # (row, zero-based column)
Edge = Tuple[Vertex, Vertex]


@dataclass(frozen=True)
class GraphSummary:
    rows: int
    columns: int
    vertices: int
    measured_vertices: int
    output_vertices: int
    horizontal_edges: int
    vertical_edges: int
    total_edges: int
    vertical_columns_1_based: Tuple[int, ...]
    definition_pass: bool


@dataclass
class BranchResult:
    corrected_output: Statevector
    raw_output: Statevector
    outcomes: Dict[Vertex, int]
    output_x: Tuple[int, int]
    output_z: Tuple[int, int]
    sampled_bits_q0q1: str


def qindex(row: int, col: int) -> int:
    """Map a graph vertex to the full circuit's Qiskit qubit index."""

    if row not in (0, 1) or not 0 <= col < COLS:
        raise ValueError(f"invalid Brickwork vertex: {(row, col)}")
    return 2 * col + row


def measured_vertices() -> Tuple[Vertex, ...]:
    """Return the causal, column-major measurement order."""

    return tuple((row, col) for col in range(MEASURED_COLS) for row in range(ROWS))


def output_vertices() -> Tuple[Vertex, Vertex]:
    return ((0, COLS - 1), (1, COLS - 1))


def horizontal_edges() -> Tuple[Edge, ...]:
    return tuple(
        ((row, col), (row, col + 1))
        for row in range(ROWS)
        for col in range(COLS - 1)
    )


def vertical_edges() -> Tuple[Edge, ...]:
    return tuple(((0, col), (1, col)) for col in sorted(VERTICAL_COLUMNS))


def graph_edges() -> Tuple[Edge, ...]:
    return horizontal_edges() + vertical_edges()


def expected_vertical_edges() -> Tuple[Edge, ...]:
    """Generate the two-row BFK09 period-8 rung rule independently."""

    result: list[Edge] = []
    for j in range(1, COLS + 1):
        if j % 8 == 3:
            for col_1_based in (j, j + 2):
                if col_1_based <= COLS:
                    result.append(((0, col_1_based - 1), (1, col_1_based - 1)))
    return tuple(result)


def graph_summary() -> GraphSummary:
    edges = graph_edges()
    definition_pass = (
        len(horizontal_edges()) == ROWS * (COLS - 1)
        and tuple(vertical_edges()) == expected_vertical_edges()
        and len(set(edges)) == len(edges)
        and COLS % 8 == 5
    )
    return GraphSummary(
        rows=ROWS,
        columns=COLS,
        vertices=N_VERTICES,
        measured_vertices=len(measured_vertices()),
        output_vertices=len(output_vertices()),
        horizontal_edges=len(horizontal_edges()),
        vertical_edges=len(vertical_edges()),
        total_edges=len(edges),
        vertical_columns_1_based=VERTICAL_COLUMNS_1_BASED,
        definition_pass=definition_pass,
    )


def measurement_angle_steps() -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Flatten the seven cells into 28 base angles for each row."""

    top: list[int] = []
    bottom: list[int] = []
    for top_cell, bottom_cell in ANGLE_CELLS_O00:
        top.extend(top_cell)
        bottom.extend(bottom_cell)
    if len(top) != MEASURED_COLS or len(bottom) != MEASURED_COLS:
        raise AssertionError("the angle table must cover exactly 28 measured columns")
    return tuple(top), tuple(bottom)


ANGLE_STEPS = measurement_angle_steps()


def base_angle(vertex: Vertex) -> float:
    row, col = vertex
    if row not in (0, 1) or not 0 <= col < MEASURED_COLS:
        raise ValueError(f"base angle is undefined for {vertex}")
    return ANGLE_STEPS[row][col] * math.pi / 4.0


def neighbours(vertex: Vertex) -> Tuple[Vertex, ...]:
    row, col = vertex
    result: list[Vertex] = []
    if col > 0:
        result.append((row, col - 1))
    if col + 1 < COLS:
        result.append((row, col + 1))
    if col in VERTICAL_COLUMNS:
        result.append((1 - row, col))
    return tuple(result)


def dependency_tables() -> Tuple[Dict[Vertex, Tuple[Vertex, ...]], Dict[Vertex, Tuple[Vertex, ...]]]:
    """Derive signal sets from the eastward flow f(r,c)=(r,c+1).

    A measurement result s_i causes X on f(i), and Z on every neighbour of
    f(i) except i.  Reversing these correction arrows gives the X/Z signal
    sources needed by each later measurement and by the output frame.
    """

    all_vertices = tuple((row, col) for col in range(COLS) for row in range(ROWS))
    x_sources: Dict[Vertex, list[Vertex]] = {vertex: [] for vertex in all_vertices}
    z_sources: Dict[Vertex, list[Vertex]] = {vertex: [] for vertex in all_vertices}

    for source in measured_vertices():
        row, col = source
        successor = (row, col + 1)
        x_sources[successor].append(source)
        for target in neighbours(successor):
            if target != source:
                z_sources[target].append(source)

    x_result = {target: tuple(sources) for target, sources in x_sources.items()}
    z_result = {target: tuple(sources) for target, sources in z_sources.items()}

    # Causality audit: every measured target may only depend on earlier cols.
    for target in measured_vertices():
        for source in x_result[target] + z_result[target]:
            if source[1] >= target[1]:
                raise AssertionError(f"non-causal dependency {source} -> {target}")
    return x_result, z_result


X_SOURCES, Z_SOURCES = dependency_tables()


def parity(outcomes: Mapping[Vertex, int], sources: Iterable[Vertex]) -> int:
    value = 0
    for source in sources:
        value ^= int(outcomes.get(source, 0)) & 1
    return value


def effective_angle(vertex: Vertex, outcomes: Mapping[Vertex, int]) -> float:
    """Compute phi' = (-1)^sX phi + sZ*pi for one measurement."""

    sx = parity(outcomes, X_SOURCES[vertex])
    sz = parity(outcomes, Z_SOURCES[vertex])
    return ((-1) ** sx) * base_angle(vertex) + sz * math.pi


def prepare_full_graph_state(circuit: QuantumCircuit) -> None:
    """Append the complete 58-vertex graph-state preparation."""

    for qubit in range(N_VERTICES):
        circuit.h(qubit)
    for first, second in graph_edges():
        circuit.cz(qindex(*first), qindex(*second))
    circuit.barrier()


def _conditional_pauli(
    circuit: QuantumCircuit,
    pauli: str,
    target_qubit: int,
    source_vertex: Vertex,
    measurement_register: ClassicalRegister,
    measurement_index: Mapping[Vertex, int],
) -> None:
    source_bit = measurement_register[measurement_index[source_vertex]]
    with circuit.if_test((source_bit, 1)):
        if pauli == "x":
            circuit.x(target_qubit)
        elif pauli == "z":
            circuit.z(target_qubit)
        else:
            raise ValueError(f"unsupported Pauli: {pauli}")


def build_full_dynamic_mbqc_circuit() -> QuantumCircuit:
    """Build the complete 58-qubit dynamic MBQC circuit.

    Instead of arithmetically evaluating phi' inside a classical expression,
    the circuit applies the equivalent conditional Pauli corrections before
    the fixed base-angle measurement.  Multiple conditional gates implement
    parity automatically because X^2 = Z^2 = I.
    """

    quantum = QuantumRegister(N_VERTICES, "q")
    measured = ClassicalRegister(len(measured_vertices()), "m")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(quantum, measured, output, name="BFK09_2x29_Grover_O00")
    prepare_full_graph_state(circuit)

    order = measured_vertices()
    mindex = {vertex: index for index, vertex in enumerate(order)}

    for vertex in order:
        target = qindex(*vertex)

        # Sequential Z then X gives the correction product X^sX Z^sZ on the
        # state before Rz(-phi), H and Z-basis readout.  X/Z anti-commutation
        # can only add a global phase when both are present.
        for source in Z_SOURCES[vertex]:
            _conditional_pauli(circuit, "z", target, source, measured, mindex)
        for source in X_SOURCES[vertex]:
            _conditional_pauli(circuit, "x", target, source, measured, mindex)

        phi = base_angle(vertex)
        if not math.isclose(phi, 0.0, abs_tol=1e-15):
            circuit.rz(-phi, target)
        circuit.h(target)
        circuit.measure(target, measured[mindex[vertex]])

        if vertex[0] == 1:
            circuit.barrier()

    # Apply the complete output Pauli frame.  Z corrections do not affect a
    # subsequent Z-basis probability, but are retained so the circuit also
    # represents the corrected output quantum state before readout.
    for row, vertex in enumerate(output_vertices()):
        target = qindex(*vertex)
        for source in Z_SOURCES[vertex]:
            _conditional_pauli(circuit, "z", target, source, measured, mindex)
        for source in X_SOURCES[vertex]:
            _conditional_pauli(circuit, "x", target, source, measured, mindex)
        circuit.measure(target, output[row])

    return circuit


def direct_grover_reference() -> Statevector:
    """Return the ideal gate-model state for the marked state 00."""

    circuit = QuantumCircuit(2)
    circuit.h([0, 1])

    # O_00 = (X tensor X) CZ (X tensor X).
    circuit.x([0, 1])
    circuit.cz(0, 1)
    circuit.x([0, 1])

    # D = (H tensor H)(Z tensor Z)CZ(H tensor H), in time order.
    circuit.h([0, 1])
    circuit.z([0, 1])
    circuit.cz(0, 1)
    circuit.h([0, 1])
    return Statevector.from_instruction(circuit)


def _extend_with_next_column(current: Statevector, new_col: int) -> Statevector:
    """Prepare |++> on q2/q3 and add every edge touching the new column."""

    plus = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    plus_pair = np.kron(plus, plus)

    # Qiskit ordering for q0=old top, q1=old bottom, q2=new top,
    # q3=new bottom is |q3 q2 q1 q0>.
    state = Statevector(np.kron(plus_pair, current.data))
    entangle = QuantumCircuit(4)
    entangle.cz(0, 2)
    entangle.cz(1, 3)
    if new_col in VERTICAL_COLUMNS:
        entangle.cz(2, 3)
    return state.evolve(entangle)


def _postselect_old_column(
    state: Statevector,
    angles: Tuple[float, float],
    outcomes: Tuple[int, int],
) -> Tuple[Statevector, float]:
    """Measure q0/q1 in XY(angles) and keep the requested branch.

    ``RZ(-phi); H; measure-Z`` realizes an XY(phi) measurement.  After the
    basis change, q0/q1 are the two least-significant Qiskit bits, so slicing
    ``old_index::4`` removes them and leaves q2/q3 as the next active column.
    """

    basis_change = QuantumCircuit(4)
    for qubit, phi in enumerate(angles):
        if not math.isclose(phi, 0.0, abs_tol=1e-15):
            basis_change.rz(-phi, qubit)
        basis_change.h(qubit)
    rotated = state.evolve(basis_change)

    top, bottom = (int(outcomes[0]) & 1, int(outcomes[1]) & 1)
    old_index = top + 2 * bottom
    remaining = np.asarray(rotated.data[old_index::4], dtype=complex)
    probability = float(np.vdot(remaining, remaining).real)
    if probability <= 1e-15:
        raise RuntimeError(f"requested zero-probability branch: outcomes={outcomes}")
    return Statevector(remaining / math.sqrt(probability)), probability


def _apply_output_frame(
    state: Statevector,
    x_bits: Tuple[int, int],
    z_bits: Tuple[int, int],
) -> Statevector:
    correction = QuantumCircuit(2)
    for row in range(ROWS):
        if z_bits[row]:
            correction.z(row)
        if x_bits[row]:
            correction.x(row)
    return state.evolve(correction)


def _sample_q0q1(state: Statevector, rng: np.random.Generator) -> str:
    probabilities = np.asarray(state.probabilities(), dtype=float)
    index = int(rng.choice(4, p=probabilities / probabilities.sum()))
    top = index & 1
    bottom = (index >> 1) & 1
    return f"{top}{bottom}"


def run_ideal_branch(
    rng: np.random.Generator,
    *,
    forced_outcomes: Mapping[Vertex, int] | None = None,
) -> BranchResult:
    """Execute one adaptive branch with Qiskit Statevector streaming."""

    plus = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    current = Statevector(np.kron(plus, plus))
    outcomes: Dict[Vertex, int] = {}

    for old_col in range(MEASURED_COLS):
        four_qubit_state = _extend_with_next_column(current, old_col + 1)
        angles = (
            effective_angle((0, old_col), outcomes),
            effective_angle((1, old_col), outcomes),
        )

        candidates: list[Tuple[Tuple[int, int], Statevector, float]] = []
        for top in (0, 1):
            for bottom in (0, 1):
                pair = (top, bottom)
                next_state, probability = _postselect_old_column(
                    four_qubit_state, angles, pair
                )
                candidates.append((pair, next_state, probability))

        if forced_outcomes is None:
            probabilities = np.array([item[2] for item in candidates], dtype=float)
            probabilities /= probabilities.sum()
            chosen = int(rng.choice(len(candidates), p=probabilities))
        else:
            requested = (
                int(forced_outcomes.get((0, old_col), 0)) & 1,
                int(forced_outcomes.get((1, old_col), 0)) & 1,
            )
            chosen = next(index for index, item in enumerate(candidates) if item[0] == requested)

        pair, current, _ = candidates[chosen]
        outcomes[(0, old_col)] = pair[0]
        outcomes[(1, old_col)] = pair[1]

    x_bits = tuple(parity(outcomes, X_SOURCES[v]) for v in output_vertices())
    z_bits = tuple(parity(outcomes, Z_SOURCES[v]) for v in output_vertices())
    raw = current
    corrected = _apply_output_frame(raw, x_bits, z_bits)
    bits = _sample_q0q1(corrected, rng)
    return BranchResult(
        corrected_output=corrected,
        raw_output=raw,
        outcomes=outcomes,
        output_x=(int(x_bits[0]), int(x_bits[1])),
        output_z=(int(z_bits[0]), int(z_bits[1])),
        sampled_bits_q0q1=bits,
    )


def state_fidelity(left: Statevector, right: Statevector) -> float:
    a = np.asarray(left.data, dtype=complex)
    b = np.asarray(right.data, dtype=complex)
    return float(abs(np.vdot(a, b)) ** 2)


def count_control_flow_blocks(circuit: QuantumCircuit) -> int:
    return sum(1 for item in circuit.data if item.operation.name == "if_else")


def validate(shots: int, seed: int) -> Dict[str, object]:
    if shots <= 0:
        raise ValueError("shots must be a positive integer")

    rng = np.random.default_rng(seed)
    graph = graph_summary()
    dynamic = build_full_dynamic_mbqc_circuit()
    reference = direct_grover_reference()

    zero_map = {vertex: 0 for vertex in measured_vertices()}
    zero = run_ideal_branch(rng, forced_outcomes=zero_map)
    zero_fidelity = state_fidelity(reference, zero.corrected_output)

    # A zero-branch test alone cannot validate feed-forward.  Replay all 56
    # branches containing exactly one flipped measurement outcome.
    single_flip_fidelities: list[float] = []
    for flipped in measured_vertices():
        branch = run_ideal_branch(rng, forced_outcomes={flipped: 1})
        single_flip_fidelities.append(state_fidelity(reference, branch.corrected_output))

    counts: Counter[str] = Counter()
    random_fidelities: list[float] = []
    frames: Counter[str] = Counter()
    for _ in range(shots):
        branch = run_ideal_branch(rng)
        counts[branch.sampled_bits_q0q1] += 1
        random_fidelities.append(state_fidelity(reference, branch.corrected_output))
        frames[
            f"X{branch.output_x[0]}{branch.output_x[1]}"
            f"Z{branch.output_z[0]}{branch.output_z[1]}"
        ] += 1

    reference_probabilities = reference.probabilities()
    target_probability = float(reference_probabilities[0])  # |q1q0>=|00>
    minimum_single = min(single_flip_fidelities, default=1.0)
    minimum_random = min(random_fidelities, default=1.0)

    passed = (
        graph.definition_pass
        and dynamic.num_qubits == 58
        and dynamic.num_clbits == 58
        and zero_fidelity > 1.0 - 1e-10
        and minimum_single > 1.0 - 1e-10
        and minimum_random > 1.0 - 1e-10
        and target_probability > 1.0 - 1e-10
        and counts.get("00", 0) == shots
    )

    return {
        "oracle": "00",
        "human_bit_order": "q0q1 (top row, bottom row)",
        "qiskit_statevector_order": "|q1 q0>",
        "graph": asdict(graph),
        "measurement_angles_pi_over_4": {
            "top_q0": list(ANGLE_STEPS[0]),
            "bottom_q1": list(ANGLE_STEPS[1]),
        },
        "flow": "f(row, col) = (row, col + 1)",
        "dynamic_circuit": {
            "qubits": dynamic.num_qubits,
            "classical_bits": dynamic.num_clbits,
            "depth": dynamic.depth(),
            "if_else_blocks": count_control_flow_blocks(dynamic),
            "measured_intermediate_vertices": len(measured_vertices()),
            "measured_output_vertices": 2,
        },
        "ideal_checker": {
            "engine": "qiskit.quantum_info.Statevector",
            "resident_qubits": 4,
            "materialized_graph_vertices": 58,
            "zero_branch_fidelity": zero_fidelity,
            "single_flip_branches_checked": len(single_flip_fidelities),
            "minimum_single_flip_fidelity": minimum_single,
            "random_branches_checked": shots,
            "minimum_random_branch_fidelity": minimum_random,
            "gate_reference_target_probability": target_probability,
            "counts_q0q1": dict(sorted(counts.items())),
            "observed_output_frames": dict(sorted(frames.items())),
        },
        "pass": passed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the supplied 2x29 BFK09 Brickwork Grover O_00 pattern."
    )
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path(__file__).with_name(
            "qiskit_bfk09_2x29_grover_o00_validation.json"
        ),
        help="validation report path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate(shots=args.shots, seed=args.seed)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    graph = report["graph"]
    ideal = report["ideal_checker"]
    dynamic = report["dynamic_circuit"]
    print(
        "[graph] "
        f"{graph['vertices']} vertices, {graph['horizontal_edges']} horizontal + "
        f"{graph['vertical_edges']} vertical CZ, definition_pass={graph['definition_pass']}"
    )
    print(
        "[dynamic] "
        f"{dynamic['qubits']} qubits, {dynamic['classical_bits']} clbits, "
        f"{dynamic['if_else_blocks']} feed-forward blocks"
    )
    print(
        "[ideal] "
        f"zero_fidelity={ideal['zero_branch_fidelity']:.12f}, "
        f"single_flip_min={ideal['minimum_single_flip_fidelity']:.12f}, "
        f"random_min={ideal['minimum_random_branch_fidelity']:.12f}, "
        f"counts_q0q1={ideal['counts_q0q1']}"
    )
    print(f"[result] PASS={report['pass']} report={args.json}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
