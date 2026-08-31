"""Shared public graph description and MBQC dependency rules.

Angles are represented as integer multiples of pi/4. This keeps the
client-server transcript exact and avoids floating-point equality problems.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable


N_QUBITS = 18
MEASURED_QUBITS = tuple(range(16))
OUTPUT_QUBITS = (16, 17)
VERTICAL_ENDPOINTS = frozenset({4, 5, 14, 15})

HORIZONTAL_EDGES = tuple(
    edge
    for column in range(8)
    for edge in (
        (2 * column, 2 * column + 2),
        (2 * column + 1, 2 * column + 3),
    )
)
VERTICAL_EDGES = ((4, 5), (14, 15))
GRAPH_EDGES = HORIZONTAL_EDGES + VERTICAL_EDGES


def grover_phi_steps(oracle: str) -> list[int]:
    """Return planned MBQC angles as multiples of pi/4.

    The oracle string is ordered q1 q0, matching Qiskit's displayed output
    order c17 c16. A value of 4 therefore represents an angle of pi.
    """

    if oracle not in {"00", "01", "10", "11"}:
        raise ValueError("oracle must be one of: 00, 01, 10, 11")

    phi = [0] * N_QUBITS
    phi[10] = phi[11] = 4

    if oracle in {"00", "10"}:
        phi[2] = phi[6] = 4
    if oracle in {"00", "01"}:
        phi[3] = phi[7] = 4

    return phi


def x_dependencies(qubit: int) -> tuple[int, ...]:
    """Return S_X(i) for flow f(i) = i + 2."""

    return () if qubit < 2 else (qubit - 2,)


def z_dependencies(qubit: int) -> tuple[int, ...]:
    """Return S_Z(i), including cross-row dependencies from vertical CZ."""

    if qubit < 4:
        return ()

    dependencies = [qubit - 4]
    if qubit in VERTICAL_ENDPOINTS:
        dependencies.append(qubit - 1 if qubit % 2 == 0 else qubit - 3)
    return tuple(dependencies)


def parity(bits: list[int], dependencies: Iterable[int]) -> int:
    """Return the XOR parity of selected prior measurement outcomes."""

    return sum(bits[index] for index in dependencies) % 2


def corrected_phi_step(qubit: int, phi_step: int, outcomes: list[int]) -> tuple[int, int, int]:
    """Return (phi_prime, x_parity, z_parity), all modulo the UBQC grid."""

    x_parity = parity(outcomes, x_dependencies(qubit))
    z_parity = parity(outcomes, z_dependencies(qubit))
    sign = -1 if x_parity else 1
    phi_prime = (sign * phi_step + 4 * z_parity) % 8
    return phi_prime, x_parity, z_parity


def normalized_counts(values: Iterable[str], outcomes: Iterable[str]) -> dict[str, int]:
    """Count values while retaining zero-count outcomes in stable order."""

    counts = Counter(values)
    return {outcome: counts.get(outcome, 0) for outcome in outcomes}


def angle_label(step: int) -> str:
    """Format an integer pi/4 angle for a human-readable transcript."""

    step %= 8
    labels = {
        0: "0",
        1: "pi/4",
        2: "pi/2",
        3: "3pi/4",
        4: "pi",
        5: "5pi/4",
        6: "3pi/2",
        7: "7pi/4",
    }
    return labels[step]

