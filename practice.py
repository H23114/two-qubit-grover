from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
import numpy as np

qc = QuantumCircuit(2)
qc.cx(0, 1)
statevector = Statevector(qc)
print(statevector)
print(Operator(qc).data)