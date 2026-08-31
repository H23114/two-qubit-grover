"""Launch Alice, Bob, and the quantum engine as isolated service loops."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from queue import Queue
from threading import Thread

import matplotlib.pyplot as plt

from .alice_client import run_alice_trial
from .bob_server import bob_server_main
from .protocol import MEASURED_QUBITS, normalized_counts
from .quantum_engine import quantum_engine_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an interactive multi-service UBQC Grover simulation."
    )
    parser.add_argument(
        "--oracle",
        choices=("00", "01", "10", "11"),
        default="00",
        help="Alice's private Grover oracle (default: 00).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=16,
        help="Number of complete client-server sessions (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20250720,
        help="Reproducible Alice/engine seed.",
    )
    return parser.parse_args()


def _contains_forbidden_private_key(value) -> bool:
    """Check that exported Bob views do not accidentally include Alice keys."""

    forbidden = {
        "oracle",
        "theta_steps",
        "theta_step",
        "r_bits",
        "r",
        "planned_phi",
        "planned_phi_step",
        "corrected_phi",
        "corrected_phi_step",
        "alice_corrected_bit",
        "corrected_output",
    }
    if isinstance(value, dict):
        return any(
            key in forbidden or _contains_forbidden_private_key(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_private_key(child) for child in value)
    return False


def summarize(runs: list[dict], oracle: str) -> dict:
    alice_outputs = [run["alice_private_view"]["corrected_output"] for run in runs]
    bob_outputs = [run["bob_view"]["raw_output"] for run in runs]

    delta_counts = {}
    max_delta_deviation = 0.0
    for qubit in MEASURED_QUBITS:
        values = [
            run["bob_view"]["measurement_messages"][qubit]["delta_step"]
            for run in runs
        ]
        counts = Counter(values)
        delta_counts[str(qubit)] = {str(step): counts.get(step, 0) for step in range(8)}
        total = len(values)
        if total:
            max_delta_deviation = max(
                max_delta_deviation,
                max(abs(counts.get(step, 0) / total - 1 / 8) for step in range(8)),
            )

    alice_counts = normalized_counts(alice_outputs, ("00", "01", "10", "11"))
    bob_counts = normalized_counts(bob_outputs, ("00", "01", "10", "11"))

    return {
        "oracle": oracle,
        "trials": len(runs),
        "alice_corrected_output_counts": alice_counts,
        "bob_raw_output_counts": bob_counts,
        "bob_delta_counts_by_qubit": delta_counts,
        "max_empirical_delta_deviation_from_uniform": max_delta_deviation,
        "all_alice_outputs_correct": alice_counts[oracle] == len(runs),
        "bob_view_contains_private_keys": any(
            _contains_forbidden_private_key(run["bob_view"]) for run in runs
        ),
        "interpretation": (
            "Alice's corrected outputs test correctness. Bob's raw output and "
            "delta distributions are finite-sample blindness diagnostics, not "
            "a standalone cryptographic proof."
        ),
    }


def plot_summary(summary: dict, output_path: Path) -> None:
    outcomes = ["00", "01", "10", "11"]
    alice = [summary["alice_corrected_output_counts"][key] for key in outcomes]
    bob = [summary["bob_raw_output_counts"][key] for key in outcomes]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    axes[0].bar(outcomes, alice, color="#174EA6")
    axes[0].set_title("Alice corrected output")
    axes[1].bar(outcomes, bob, color="#2A7F62")
    axes[1].set_title("Bob raw output")
    for axis in axes:
        axis.set_xlabel("c17 c16")
        axis.grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].set_ylabel("Count")
    figure.suptitle(f"Interactive UBQC Grover (oracle {summary['oracle']})")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.trials <= 0:
        raise ValueError("trials must be positive")

    alice_to_bob = Queue()
    bob_to_alice = Queue()
    engine_requests = Queue()
    engine_to_alice = Queue()
    engine_to_bob = Queue()

    # The roles communicate only through explicit messages. Service threads
    # are used because the managed Windows sandbox blocks multiprocessing IPC
    # pipes. These service APIs can later be attached to sockets or processes
    # without changing the UBQC protocol logic.
    engine_service = Thread(
        name="quantum-engine",
        target=quantum_engine_main,
        args=(engine_requests, engine_to_alice, engine_to_bob),
        daemon=True,
    )
    bob_service = Thread(
        name="bob-server",
        target=bob_server_main,
        args=(alice_to_bob, bob_to_alice, engine_requests, engine_to_bob),
        daemon=True,
    )

    engine_service.start()
    bob_service.start()

    runs = []
    try:
        for trial in range(args.trials):
            runs.append(
                run_alice_trial(
                    oracle=args.oracle,
                    trial_number=trial,
                    seed=args.seed + trial * 104729,
                    alice_to_bob=alice_to_bob,
                    bob_to_alice=bob_to_alice,
                    engine_requests=engine_requests,
                    engine_to_alice=engine_to_alice,
                )
            )
    finally:
        alice_to_bob.put({"type": "shutdown"})
        bob_service.join(timeout=10)

        engine_requests.put({"type": "shutdown", "sender": "alice"})
        engine_service.join(timeout=10)

    summary = summarize(runs, args.oracle)
    if not summary["all_alice_outputs_correct"]:
        raise RuntimeError(f"UBQC correctness check failed: {summary}")
    if summary["bob_view_contains_private_keys"]:
        raise RuntimeError("Bob transcript leaked an Alice-private field")

    output_dir = Path(__file__).resolve().parent.parent
    transcript_path = output_dir / "UBQC_transcript.json"
    summary_path = output_dir / "UBQC_summary.json"
    plot_path = output_dir / "UBQC_blindness.png"

    transcript_path.write_text(
        json.dumps(
            {
                "simulation_model": {
                    "roles": ["Alice client", "Bob service", "quantum engine"],
                    "service_loop_isolation": True,
                    "transport": "in-memory message queues",
                    "security_boundary": (
                        "The quantum engine is an ideal functionality. The result "
                        "tests protocol behavior and transcript separation, not runtime "
                        "memory isolation against a malicious host."
                    ),
                },
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_summary(summary, plot_path)

    print(f"[verify] Alice outputs: {summary['alice_corrected_output_counts']}")
    print(f"[blindness] Bob raw outputs: {summary['bob_raw_output_counts']}")
    print(f"[transcript] {transcript_path}")
    print(f"[summary] {summary_path}")
    print(f"[plot] {plot_path}")


if __name__ == "__main__":
    main()
