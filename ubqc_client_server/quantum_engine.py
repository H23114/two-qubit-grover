"""Ideal quantum-channel service backed by Qiskit Statevector.

The engine models the physical quantum system. Alice may privately request
state preparation, while Bob may request graph measurements. Bob never gets
the statevector or Alice's theta values through his interface.

This service is an ideal functionality needed for a classical simulation. It
does not claim that a statevector is cryptographically hidden from code with
runtime-memory access.
"""

from __future__ import annotations

from math import pi
from queue import Queue

from qiskit.circuit.library import CZGate, HGate, RZGate
from qiskit.quantum_info import Statevector

from .protocol import GRAPH_EDGES, N_QUBITS


def _prepare_state(theta_steps: list[int], seed: int) -> Statevector:
    """Prepare Alice's rotated |+_theta> states and Bob's public graph."""

    if len(theta_steps) != N_QUBITS:
        raise ValueError(f"expected {N_QUBITS} theta values")

    state = Statevector.from_int(0, 2**N_QUBITS)
    state.seed(seed)

    for qubit, theta_step in enumerate(theta_steps):
        state = state.evolve(HGate(), qargs=[qubit])
        state = state.evolve(RZGate(theta_step * pi / 4), qargs=[qubit])

    for first, second in GRAPH_EDGES:
        state = state.evolve(CZGate(), qargs=[first, second])

    return state


def _measure_xy(state: Statevector, qubit: int, delta_step: int) -> tuple[int, Statevector]:
    """Measure one qubit in the X(delta) basis."""

    delta = (delta_step % 8) * pi / 4
    state = state.evolve(RZGate(-delta), qargs=[qubit])
    state = state.evolve(HGate(), qargs=[qubit])
    outcome, collapsed = state.measure([qubit])
    return int(outcome), collapsed


def _measure_z(state: Statevector, qubit: int) -> tuple[int, Statevector]:
    """Measure one output qubit in the computational basis."""

    outcome, collapsed = state.measure([qubit])
    return int(outcome), collapsed


def quantum_engine_main(
    requests: Queue,
    alice_responses: Queue,
    bob_responses: Queue,
) -> None:
    """Serve private preparation and Bob's measurement requests."""

    state: Statevector | None = None
    active_trial: str | None = None

    while True:
        message = requests.get()
        message_type = message["type"]
        sender = message["sender"]

        try:
            if message_type == "shutdown":
                return

            if message_type == "prepare":
                if sender != "alice":
                    raise PermissionError("only Alice may prepare private states")
                state = _prepare_state(message["theta_steps"], message["seed"])
                active_trial = message["trial_id"]
                alice_responses.put(
                    {"type": "prepared", "trial_id": active_trial, "ok": True}
                )
                continue

            if sender != "bob":
                raise PermissionError("only Bob may operate on the received graph")
            if state is None or active_trial != message["trial_id"]:
                raise RuntimeError("no matching prepared quantum state")

            if message_type == "measure_xy":
                raw_bit, state = _measure_xy(
                    state,
                    qubit=message["qubit"],
                    delta_step=message["delta_step"],
                )
                bob_responses.put(
                    {
                        "type": "measurement_result",
                        "trial_id": active_trial,
                        "qubit": message["qubit"],
                        "raw_bit": raw_bit,
                    }
                )
                continue

            if message_type == "measure_outputs":
                output_bits = []
                for qubit in message["qubits"]:
                    raw_bit, state = _measure_z(state, qubit)
                    output_bits.append(raw_bit)
                bob_responses.put(
                    {
                        "type": "output_result",
                        "trial_id": active_trial,
                        "raw_output_bits": output_bits,
                    }
                )
                state = None
                active_trial = None
                continue

            raise ValueError(f"unknown engine message type: {message_type}")
        except Exception as exc:  # Return process errors instead of deadlocking.
            response = {
                "type": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "trial_id": message.get("trial_id"),
            }
            (alice_responses if sender == "alice" else bob_responses).put(response)
