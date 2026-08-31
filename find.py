import json
from datetime import datetime
from qiskit_ibm_runtime import QiskitRuntimeService

RESULT_PATH = r"C:\Users\2603087\Documents\04. Repo\two-qubit-grover\ibm_hardware_results\IBM_d9hhk350k0jc738i703g_result.json"

with open(RESULT_PATH, encoding="utf-8") as file:
    result = json.load(file)

service = QiskitRuntimeService()
backend = service.backend(
    result["backend"],
    use_fractional_gates=False,
)

job_time = datetime.fromisoformat(result["submitted_at"])
properties = backend.properties(datetime=job_time)

print(result["final_logical_to_physical"])
print(result["physical_qubits_touched"])

physical_q = result["final_logical_to_physical"]["q109"]

print("physical qubit:", physical_q)
print("T1 (us):", properties.t1(physical_q) * 1e6)
print("T2 (us):", properties.t2(physical_q) * 1e6)
print("readout error:", properties.readout_error(physical_q))
print("measurement duration (us):",
      properties.readout_length(physical_q) * 1e6)