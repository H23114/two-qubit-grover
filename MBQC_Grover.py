"""Two-qubit Grover search implemented with the paper's MBQC pattern.

This program follows Algorithms 1-3 from:

    "Simulation of Two-Qubit Grover's Algorithm in MBQC with UBQC"

The computation uses an 18-qubit, 2 x 9 open graph state. Qubits q0 and
q1 are the logical inputs, while q16 and q17 are the logical outputs.
All non-output qubits are measured adaptively in the XY plane.

Indexing of the graph:

    q0  -- q2  -- q4  -- q6  -- q8  -- q10 -- q12 -- q14 -- q16
                   |                                      |
    q1  -- q3  -- q5  -- q7  -- q9  -- q11 -- q13 -- q15 -- q17

The vertical CZ edges are (q4, q5) and (q14, q15). The first edge
implements the oracle CZ and the second edge implements the diffusion CZ.

For each measured qubit qi, the planned angle phi_i is corrected using
the outcomes of previously measured qubits:

    phi_i' = (-1)^x_i * phi_i + pi * z_i,

where x_i and z_i are the parities of the X- and Z-dependency outcomes.
Following the paper's Qiskit implementation, these dependencies are
realized as conditional Pauli gates before the XY-plane measurement:

    M_i(phi_i') = M_i^Z H Rz(-phi_i) X^x_i Z^z_i.

The default oracle is "00". Use --oracle to select 00, 01, 10, or 11.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from numpy import pi
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.result import marginal_counts

try:
    from qiskit_viz_utils import draw_circuit, get_counts, plot_joint, plot_marginal
except ModuleNotFoundError:
    # This fallback keeps the generated script executable from the Codex
    # workspace while reusing the visualization helper in the project repo.
    project_dir = Path(
        r"C:\Users\2603087\Documents\04. Repo\two-qubit-grover"
    )
    if not (project_dir / "qiskit_viz_utils.py").exists():
        raise
    sys.path.insert(0, str(project_dir))
    from qiskit_viz_utils import (  # type: ignore[no-redef]
        draw_circuit,
        get_counts,
        plot_joint,
        plot_marginal,
    )


N_QUBITS = 18
INPUT_QUBITS = (0, 1)
OUTPUT_QUBITS = (16, 17)

# A qubit belongs to this set when it is an endpoint of a vertical CZ edge.
# Only the even endpoint is used when the graph-state CZ gates are created.
VERTICAL_CZ_QUBITS = frozenset({4, 5, 14, 15})
VERTICAL_CZ_EDGES = ((4, 5), (14, 15))


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the oracle and simulator shots."""

    parser = argparse.ArgumentParser(
        description="Simulate the paper's two-qubit Grover MBQC pattern."
    )
    parser.add_argument(
        "--oracle",
        choices=("00", "01", "10", "11"),
        default="00",
        help="Two-bit state marked by the Grover oracle (default: 00).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Number of AerSimulator shots (default: 1024).",
    )
    return parser.parse_args()


def prepare_mbqc_graph(qc: QuantumCircuit) -> None:
    """Prepare the 18-qubit 2 x 9 graph state from Algorithm 1.

    Every vertex starts in |+>. Horizontal CZ gates connect adjacent
    columns in each row, and two vertical CZ gates provide the logical
    two-qubit interactions required by Grover's algorithm.
    """

    # Qiskit initializes qubits in |0>, so H prepares every vertex in |+>.
    for qubit in range(N_QUBITS):
        qc.h(qubit)

    # Horizontal edges: even indices form the top row and odd indices form
    # the bottom row. Each step advances by one graph column, i.e. two IDs.
    for column in range(8):
        top = 2 * column
        bottom = top + 1
        qc.cz(top, top + 2)
        qc.cz(bottom, bottom + 2)

    # Vertical edges implementing the oracle and diffusion interactions.
    for top, bottom in VERTICAL_CZ_EDGES:
        qc.cz(top, bottom)

    # Keep graph preparation visually separate from adaptive measurements.
    qc.barrier()


def grover_measurement_angles(oracle: str) -> list[float]:
    """Return the paper's uncorrected measurement angles phi_i.

    Qiskit output strings are ordered c17 c16, so the oracle string follows
    the usual two-bit order q1 q0. For example, oracle "10" means that the
    bottom logical bit is 1 and the top logical bit is 0.

    The fixed pi angles on q10 and q11 implement the Z gates in the
    diffusion operator. The oracle-dependent pi angles implement the X
    gates surrounding the oracle CZ.
    """

    if oracle not in {"00", "01", "10", "11"}:
        raise ValueError("oracle must be one of: 00, 01, 10, 11")

    angles = [0.0] * N_QUBITS

    # Fixed Z gates in the diffusion operator.
    angles[10] = pi
    angles[11] = pi

    # Apply X on the top logical row when the marked q0 bit is zero.
    if oracle in {"00", "10"}:
        angles[2] = pi
        angles[6] = pi

    # Apply X on the bottom logical row when the marked q1 bit is zero.
    if oracle in {"00", "01"}:
        angles[3] = pi
        angles[7] = pi

    return angles


def x_dependencies(qubit: int) -> tuple[int, ...]:
    """Return S_X(i) for the flow f(i) = i + 2."""

    if qubit < 2:
        return ()
    return (qubit - 2,)


def z_dependencies(qubit: int) -> tuple[int, ...]:
    """Return S_Z(i), including dependencies from vertical CZ edges."""

    if qubit < 4:
        return ()

    dependencies = [qubit - 4]

    # At a vertical CZ endpoint, an X byproduct on the opposite row
    # propagates through CZ and becomes an additional local Z byproduct.
    if qubit in VERTICAL_CZ_QUBITS:
        if qubit % 2 == 0:
            dependencies.append(qubit - 1)
        else:
            dependencies.append(qubit - 3)

    return tuple(dependencies)


def conditional_x(
    qc: QuantumCircuit,
    target: int,
    source: int,
    classical: ClassicalRegister,
) -> None:
    """Apply X to target when the previous outcome s_source equals one."""

    with qc.if_test((classical[source], 1)):
        qc.x(target)


def conditional_z(
    qc: QuantumCircuit,
    target: int,
    source: int,
    classical: ClassicalRegister,
) -> None:
    """Apply Z to target when the previous outcome s_source equals one."""

    with qc.if_test((classical[source], 1)):
        qc.z(target)


def measure_xy_with_corrections(
    qc: QuantumCircuit,
    qubit: int,
    phi: float,
    classical: ClassicalRegister,
) -> None:
    """Measure qi at its corrected MBQC angle, following Algorithm 2.

    The conditional Z gates implement the Z dependencies, and the
    conditional X gate implements the X dependency. Applying Rz(-phi), H,
    and a computational-basis measurement realizes an X(phi)-axis
    measurement on a circuit-based platform.
    """

    # Z corrections must be placed before the X correction to match
    # M(phi') = M(phi) X^x Z^z when operators act from right to left.
    for source in z_dependencies(qubit):
        conditional_z(qc, qubit, source, classical)

    for source in x_dependencies(qubit):
        conditional_x(qc, qubit, source, classical)

    # Rz(0) is omitted from the drawing because it is the identity.
    if phi != 0.0:
        qc.rz(-phi, qubit)

    qc.h(qubit)
    qc.measure(qubit, classical[qubit])


def build_mbqc_grover(oracle: str) -> QuantumCircuit:
    """Build the complete non-blind two-qubit Grover MBQC circuit."""

    quantum = QuantumRegister(N_QUBITS, "q")
    classical = ClassicalRegister(N_QUBITS, "c")
    qc = QuantumCircuit(quantum, classical)

    prepare_mbqc_graph(qc)
    angles = grover_measurement_angles(oracle)

    # Measure all non-output vertices in ascending index order. A barrier
    # after each graph column keeps the rendered circuit stage-aligned.
    for qubit in range(16):
        measure_xy_with_corrections(qc, qubit, angles[qubit], classical)
        if qubit % 2 == 1:
            qc.barrier()

    # The full output Pauli frames also contain Z corrections. They can be
    # omitted here because q16 and q17 are immediately measured in the Z
    # basis, where a preceding Z changes only phase, not outcome probability.
    conditional_x(qc, 16, 14, classical)
    qc.measure(16, classical[16])

    conditional_x(qc, 17, 15, classical)
    qc.measure(17, classical[17])

    return qc


def create_visualizations(
    qc: QuantumCircuit,
    oracle: str,
    shots: int,
    output_dir: Path,
) -> dict[str, int]:
    """Run the circuit and create the same plot types as the gate demos."""

    circuit_path = output_dir / "Grover_circuit.png"
    joint_path = output_dir / "Grover_joint.png"
    result_path = output_dir / "Grover_result.png"

    draw_circuit(qc, str(circuit_path))
    counts = get_counts(qc, shots=shots)

    # Plot only the final measured graph column and logical outputs. Plotting
    # all 18 bits would create up to 1024 bars and would not be readable.
    final_stage_counts = marginal_counts(counts, indices=[14, 15, 16, 17])
    plot_joint(
        final_stage_counts,
        str(joint_path),
        title="Joint distribution: c17 c16 c15 c14",
    )

    output_counts = plot_marginal(
        counts,
        indices=[16, 17],
        filename=str(result_path),
        title=f"Two-qubit Grover output: c17 c16 (oracle {oracle})",
    )

    return output_counts


def main() -> None:
    """Build, simulate, plot, and verify the selected Grover oracle."""

    args = parse_args()
    if args.shots <= 0:
        raise ValueError("shots must be a positive integer")

    circuit = build_mbqc_grover(args.oracle)
    output_dir = Path(__file__).resolve().parent
    output_counts = create_visualizations(
        circuit,
        oracle=args.oracle,
        shots=args.shots,
        output_dir=output_dir,
    )

    # For an ideal simulator, the corrected output is deterministic and must
    # match the marked state. Raise an explicit error if the pattern regresses.
    unexpected = {
        state: count
        for state, count in output_counts.items()
        if state != args.oracle and count != 0
    }
    if unexpected:
        raise RuntimeError(
            f"Grover output does not match oracle {args.oracle}: {output_counts}"
        )

    print(f"[verify] oracle={args.oracle}, output_counts={output_counts}")


if __name__ == "__main__":
    main()
