"""Bob service and Bob-visible transcript collection."""

from __future__ import annotations

from queue import Queue

from .protocol import GRAPH_EDGES, N_QUBITS, OUTPUT_QUBITS, angle_label


def _expect_ok(response: dict) -> dict:
    if response.get("type") == "error":
        raise RuntimeError(response["error"])
    return response


def bob_server_main(
    alice_requests: Queue,
    alice_responses: Queue,
    engine_requests: Queue,
    engine_responses: Queue,
) -> None:
    """Process Alice's public UBQC messages without receiving private keys."""

    transcripts: dict[str, dict] = {}

    while True:
        message = alice_requests.get()
        message_type = message["type"]

        if message_type == "shutdown":
            return

        trial_id = message["trial_id"]

        try:
            if message_type == "start":
                transcripts[trial_id] = {
                    "trial_id": trial_id,
                    "public_graph": {
                        "number_of_qubits": N_QUBITS,
                        "edges": [list(edge) for edge in GRAPH_EDGES],
                        "output_qubits": list(OUTPUT_QUBITS),
                    },
                    "measurement_messages": [],
                    "raw_output": None,
                }
                alice_responses.put({"type": "started", "trial_id": trial_id})
                continue

            if trial_id not in transcripts:
                raise RuntimeError("trial has not been started")

            if message_type == "measure":
                public_event = {
                    "qubit": message["qubit"],
                    "delta_step": message["delta_step"],
                    "delta": angle_label(message["delta_step"]),
                }
                engine_requests.put(
                    {
                        "type": "measure_xy",
                        "sender": "bob",
                        "trial_id": trial_id,
                        "qubit": message["qubit"],
                        "delta_step": message["delta_step"],
                    }
                )
                result = _expect_ok(engine_responses.get())
                public_event["raw_bit"] = result["raw_bit"]
                transcripts[trial_id]["measurement_messages"].append(public_event)
                alice_responses.put(
                    {
                        "type": "measurement_result",
                        "trial_id": trial_id,
                        "qubit": message["qubit"],
                        "raw_bit": result["raw_bit"],
                    }
                )
                continue

            if message_type == "measure_outputs":
                engine_requests.put(
                    {
                        "type": "measure_outputs",
                        "sender": "bob",
                        "trial_id": trial_id,
                        "qubits": list(OUTPUT_QUBITS),
                    }
                )
                result = _expect_ok(engine_responses.get())
                top, bottom = result["raw_output_bits"]
                raw_output = f"{bottom}{top}"  # Display order c17 c16.
                transcripts[trial_id]["raw_output"] = raw_output
                alice_responses.put(
                    {
                        "type": "output_result",
                        "trial_id": trial_id,
                        "raw_output_bits": result["raw_output_bits"],
                    }
                )
                continue

            if message_type == "finish":
                alice_responses.put(
                    {
                        "type": "bob_transcript",
                        "trial_id": trial_id,
                        "bob_view": transcripts.pop(trial_id),
                    }
                )
                continue

            raise ValueError(f"unknown Bob message type: {message_type}")
        except Exception as exc:
            alice_responses.put(
                {
                    "type": "error",
                    "trial_id": trial_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
