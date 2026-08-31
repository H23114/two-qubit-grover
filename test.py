from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from numpy import pi

from qiskit_viz_utils import draw_circuit

qr = QuantumRegister(1, 'q')
cr = ClassicalRegister(1, 'c')
qc = QuantumCircuit(qr, cr)

qc.rz(pi/4,0)
qc.h(0)
qc.measure(0, cr[0])

sim = AerSimulator()
result = sim.run(qc, shots=1024).result()
print(result.get_counts())

# 第一類:畫電路圖
draw_circuit(qc, "circuit.png")