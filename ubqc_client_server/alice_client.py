"""Alice client logic for interactive UBQC Grover sessions."""

from __future__ import annotations

from queue import Queue
from random import Random

from .protocol import (
    MEASURED_QUBITS,
    N_QUBITS,
    angle_label,
    corrected_phi_step,
    grover_phi_steps,
)


def _receive(queue: Queue, expected_type: str) -> dict:
    response = queue.get()
    if response.get("type") == "error":
        raise RuntimeError(response["error"])
    if response.get("type") != expected_type:
        raise RuntimeError(
            f"expected {expected_type}, received {response.get('type')}"
        )
    return response


def run_alice_trial(
    oracle: str,
    trial_number: int,
    seed: int,
    alice_to_bob: Queue,
    bob_to_alice: Queue,
    engine_requests: Queue,
    engine_to_alice: Queue,
) -> dict:
    """Run one complete interactive client-server UBQC session."""

    trial_id = f"trial-{trial_number:04d}"
    rng = Random(seed)
    theta_steps = [rng.randrange(8) for _ in range(N_QUBITS)]
    r_bits = [rng.randrange(2) for _ in MEASURED_QUBITS]
    phi_steps = grover_phi_steps(oracle)

    # This private request models Alice sending quantum states rather than a
    # classical preparation circuit. Bob receives no theta values.
    engine_requests.put(
        {
            "type": "prepare",
            "sender": "alice",
            "trial_id": trial_id,
            "theta_steps": theta_steps,
            "seed": seed ^ 0x5A17,
        }
    )
    _receive(engine_to_alice, "prepared")

    alice_to_bob.put({"type": "start", "trial_id": trial_id})
    _receive(bob_to_alice, "started")

    corrected_outcomes: list[int] = []
    alice_events = []

    for qubit in MEASURED_QUBITS:
        phi_prime, x_parity, z_parity = corrected_phi_step(
            qubit,
            phi_steps[qubit],
            corrected_outcomes,
        )
        delta_step = (phi_prime + theta_steps[qubit] + 4 * r_bits[qubit]) % 8

        alice_to_bob.put(
            {
                "type": "measure",
                "trial_id": trial_id,
                "qubit": qubit,
                "delta_step": delta_step,
            }
        )
        response = _receive(bob_to_alice, "measurement_result")
        raw_bit = response["raw_bit"]
        corrected_bit = raw_bit ^ r_bits[qubit]
        corrected_outcomes.append(corrected_bit)

        alice_events.append(
            {
                "qubit": qubit,
                "planned_phi_step": phi_steps[qubit],
                "planned_phi": angle_label(phi_steps[qubit]),
                "x_parity": x_parity,
                "z_parity": z_parity,
                "corrected_phi_step": phi_prime,
                "corrected_phi": angle_label(phi_prime),
                "theta_step": theta_steps[qubit],
                "theta": angle_label(theta_steps[qubit]),
                "r": r_bits[qubit],
                "delta_step": delta_step,
                "delta": angle_label(delta_step),
                "bob_raw_bit": raw_bit,
                "alice_corrected_bit": corrected_bit,
            }
        )

    # Bob measures the two outputs without learning the final X-frame keys.
    # Alice classically removes X^s14 and X^s15 from the returned Z outcomes.
    alice_to_bob.put({"type": "measure_outputs", "trial_id": trial_id})
    output_response = _receive(bob_to_alice, "output_result")
    raw_top, raw_bottom = output_response["raw_output_bits"]
    corrected_top = raw_top ^ corrected_outcomes[14]
    corrected_bottom = raw_bottom ^ corrected_outcomes[15]
    corrected_output = f"{corrected_bottom}{corrected_top}"
    raw_output = f"{raw_bottom}{raw_top}"

    alice_to_bob.put({"type": "finish", "trial_id": trial_id})
    bob_transcript = _receive(bob_to_alice, "bob_transcript")["bob_view"]

    return {
        "trial_id": trial_id,
        "alice_private_view": {
            "oracle": oracle,
            "theta_steps": theta_steps,
            "r_bits": r_bits,
            "measurement_events": alice_events,
            "raw_output_from_bob": raw_output,
            "output_x_frame": {
                "q16_from_s14": corrected_outcomes[14],
                "q17_from_s15": corrected_outcomes[15],
            },
            "corrected_output": corrected_output,
        },
        "bob_view": bob_transcript,
    }
