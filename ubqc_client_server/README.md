# Interactive UBQC Grover Simulation

This package separates the protocol into three local service loops:

- **Alice client** owns the Grover oracle, random preparation angles `theta`,
  one-time-pad bits `r`, corrected outcomes, and final output correction.
- **Bob server** receives only the public graph, blind measurement angles
  `delta`, raw measurement bits, and raw output bits.
- **Quantum engine** uses Qiskit `Statevector` to emulate the quantum states
  and measurements without exposing amplitudes or Alice's preparation angles
  through Bob's interface.

Run from the parent directory with the project's Python environment:

```powershell
& 'C:\Users\2603087\Documents\04. Repo\two-qubit-grover\.venv\Scripts\python.exe' `
  -m ubqc_client_server.run_demo --oracle 00 --trials 16
```

Outputs are written to the parent directory:

- `UBQC_transcript.json`: complete Alice-private and Bob-visible views.
- `UBQC_summary.json`: correctness and finite-sample blindness diagnostics.
- `UBQC_blindness.png`: Alice corrected output versus Bob raw output.

The quantum engine is an ideal simulation functionality. This demonstrates
message flow, adaptive computation, output masking, and transcript separation;
it is not a runtime-memory security proof against a Bob who can inspect the
engine's classical statevector representation. The managed Windows environment
uses service threads because it blocks multiprocessing IPC pipes; the role APIs
can later be connected with process queues or sockets without changing the
protocol logic.
