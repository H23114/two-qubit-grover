import os

from qiskit_ibm_runtime import QiskitRuntimeService


token = os.environ.get("IBM_QUANTUM_TOKEN")
instance = os.environ.get("IBM_QUANTUM_INSTANCE")

if not token or not instance:
    raise RuntimeError(
        "Set IBM_QUANTUM_TOKEN and IBM_QUANTUM_INSTANCE before running this script."
    )

QiskitRuntimeService.save_account(
    channel="ibm_quantum_platform",
    token=token,
    instance=instance,
    set_as_default=True,
    overwrite=True,
)
